"""Abstract base runner providing training loop, checkpointing, EMA, and evaluation scaffolding."""

import argparse
import datetime
import os
import time
import traceback
from abc import ABC, abstractmethod

import torch
import torch.distributed as dist
import yaml
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.autonotebook import tqdm

from runners.ema import EMA
from runners.utils import get_dataset, make_dir, make_save_dirs, remove_file


class BaseRunner(ABC):
    def __init__(self, config):
        self.net = None
        self.optimizer = None
        self.scheduler = None
        self.config = config
        self.is_main_process = bool(
            not self.config.training.use_DDP or self.config.training.local_rank == 0
        )
        self.global_epoch = 0
        if config.args.sample_at_start:
            self.global_step = -1  # global step
        else:
            self.global_step = 0

        self.GAN_buffer = {}
        self.topk_checkpoints = {}

        self.config.result = argparse.Namespace()
        (
            self.config.result.result_path,
            self.config.result.image_path,
            self.config.result.ckpt_path,
            self.config.result.log_path,
            self.config.result.sample_path,
            self.config.result.sample_to_eval_path,
        ) = make_save_dirs(
            self.config.args,
            prefix=self.config.data.dataset_name,
            suffix=self.config.model.model_name,
        )

        self.logger("save training results to " + self.config.result.result_path)

        self.save_config()
        self.writer = SummaryWriter(self.config.result.log_path)

        self.net, self.optimizer, self.scheduler = (
            self.initialize_model_optimizer_scheduler(self.config)
        )

        self.print_model_summary(self.net)

        self.use_ema = (
            False
            if not self.config.model.__contains__("EMA")
            else self.config.model.EMA.use_ema
        )
        if self.use_ema:
            self.ema = EMA(self.config.model.EMA.ema_decay)
            self.update_ema_interval = self.config.model.EMA.update_ema_interval
            self.start_ema_step = self.config.model.EMA.start_ema_step
            self.ema.register(self.net)

        self.use_amp = getattr(self.config.training, "use_amp", False)
        self.scaler = GradScaler("cuda") if self.use_amp else None

        self.load_model_from_checkpoint()

        if self.config.training.use_DDP:
            self.net = DDP(
                self.net,
                device_ids=[self.config.training.local_rank],
                output_device=self.config.training.local_rank,
            )
        else:
            self.net = self.net.to(self.config.training.device[0])

    def logger(self, msg, **kwargs):
        if self.is_main_process:
            print(msg, **kwargs)

    def save_config(self):
        if self.is_main_process:
            save_path = os.path.join(self.config.result.ckpt_path, "config.yaml")
            save_config = self.config
            with open(save_path, "w") as f:
                yaml.dump(save_config, f)

    def initialize_model_optimizer_scheduler(self, config, is_test=False):
        """Build and return the model, optimizer list, and scheduler list."""
        net = self.initialize_model(config)
        optimizer, scheduler = None, None
        if not is_test:
            optimizer, scheduler = self.initialize_optimizer_scheduler(net, config)
        return net, optimizer, scheduler

    def load_model_from_checkpoint(self):
        model_states = None
        if (
            self.config.model.__contains__("model_load_path")
            and self.config.model.model_load_path is not None
        ):
            self.logger(
                f"load model {self.config.model.model_name} from {self.config.model.model_load_path}"
            )
            model_states = torch.load(
                self.config.model.model_load_path, map_location="cpu"
            )

            self.global_epoch = model_states["epoch"]
            self.global_step = model_states["step"]

            self.net.load_state_dict(model_states["model"])

            if self.use_ema:
                self.ema.shadow = model_states["ema"]
                self.ema.reset_device(self.net)

            if self.config.args.train and (
                self.config.model.__contains__("optim_sche_load_path")
                and self.config.model.optim_sche_load_path is not None
            ):
                optimizer_scheduler_states = torch.load(
                    self.config.model.optim_sche_load_path, map_location="cpu"
                )
                for i in range(len(self.optimizer)):
                    self.optimizer[i].load_state_dict(
                        optimizer_scheduler_states["optimizer"][i]
                    )

                if self.scheduler is not None:
                    for i in range(len(self.optimizer)):
                        self.scheduler[i].load_state_dict(
                            optimizer_scheduler_states["scheduler"][i]
                        )
        return model_states

    def get_checkpoint_states(self, stage="epoch_end"):
        optimizer_state = []
        for i in range(len(self.optimizer)):
            optimizer_state.append(self.optimizer[i].state_dict())

        scheduler_state = []
        for i in range(len(self.scheduler)):
            scheduler_state.append(self.scheduler[i].state_dict())

        optimizer_scheduler_states = {
            "optimizer": optimizer_state,
            "scheduler": scheduler_state,
        }

        model_states = {
            "step": self.global_step,
        }

        if self.config.training.use_DDP:
            model_states["model"] = self.net.module.state_dict()
        else:
            model_states["model"] = self.net.state_dict()

        if stage == "exception":
            model_states["epoch"] = self.global_epoch
        else:
            model_states["epoch"] = self.global_epoch + 1

        if self.use_ema:
            model_states["ema"] = self.ema.shadow
        return model_states, optimizer_scheduler_states

    def step_ema(self):
        with_decay = not self.global_step < self.start_ema_step
        if self.config.training.use_DDP:
            self.ema.update(self.net.module, with_decay=with_decay)
        else:
            self.ema.update(self.net, with_decay=with_decay)

    def apply_ema(self):
        if self.use_ema:
            if self.config.training.use_DDP:
                self.ema.apply_shadow(self.net.module)
            else:
                self.ema.apply_shadow(self.net)

    def restore_ema(self):
        if self.use_ema:
            if self.config.training.use_DDP:
                self.ema.restore(self.net.module)
            else:
                self.ema.restore(self.net)

    @torch.no_grad()
    def validation_step(self, val_batch, epoch, step):
        self.apply_ema()
        self.net.eval()
        self.loss_fn(
            net=self.net,
            batch=val_batch,
            epoch=epoch,
            step=step,
            opt_idx=0,
            stage="val_step",
        )
        if len(self.optimizer) > 1:
            self.loss_fn(
                net=self.net,
                batch=val_batch,
                epoch=epoch,
                step=step,
                opt_idx=1,
                stage="val_step",
            )
        self.restore_ema()

    @torch.no_grad()
    def validation_epoch(self, val_loader, epoch):
        self.apply_ema()
        self.net.eval()

        pbar = tqdm(
            val_loader,
            total=len(val_loader),
            smoothing=0.01,
            disable=not self.is_main_process,
        )
        step = 0
        loss_sum = 0.0
        dloss_sum = 0.0
        for val_batch in pbar:
            loss = self.loss_fn(
                net=self.net,
                batch=val_batch,
                epoch=epoch,
                step=step,
                opt_idx=0,
                stage="val",
                write=False,
            )
            loss_sum += loss
            if len(self.optimizer) > 1:
                loss = self.loss_fn(
                    net=self.net,
                    batch=val_batch,
                    epoch=epoch,
                    step=step,
                    opt_idx=1,
                    stage="val",
                    write=False,
                )
                dloss_sum += loss
            step += 1
        average_loss = loss_sum / step
        if self.is_main_process:
            self.writer.add_scalar("val_epoch/loss", average_loss, epoch)
            if len(self.optimizer) > 1:
                average_dloss = dloss_sum / step
                self.writer.add_scalar("val_dloss_epoch/loss", average_dloss, epoch)
        self.restore_ema()
        return average_loss

    @torch.no_grad()
    def sample_step(self, train_batch, val_batch):
        self.apply_ema()
        self.net.eval()
        sample_path = make_dir(
            os.path.join(self.config.result.image_path, str(self.global_step))
        )
        if self.config.training.use_DDP:
            self.sample(self.net.module, train_batch, sample_path, stage="train")
            self.sample(self.net.module, val_batch, sample_path, stage="val")
        else:
            self.sample(self.net, train_batch, sample_path, stage="train")
            self.sample(self.net, val_batch, sample_path, stage="val")
        self.restore_ema()

    @abstractmethod
    def print_model_summary(self, net):
        pass

    @abstractmethod
    def initialize_model(self, config):
        """Build and return the model as an nn.Module."""
        pass

    @abstractmethod
    def initialize_optimizer_scheduler(self, net, config):
        """Build and return optimizer list and scheduler list for the given model."""
        pass

    @abstractmethod
    def loss_fn(self, net, batch, epoch, step, opt_idx=0, stage="train", write=True):
        """Compute and return a scalar loss for the given batch."""
        pass

    @abstractmethod
    def sample(self, net, batch, sample_path, stage="train"):
        """Generate samples from a single batch and save to sample_path."""
        pass

    @abstractmethod
    def sample_to_eval(self, net, test_loader, sample_path):
        """Generate samples over the full test set and save to sample_path for metric computation."""
        pass

    def on_save_checkpoint(
        self, net, train_loader, val_loader, epoch, step
    ):  # noqa: B027
        """Hook called before saving a checkpoint; override for custom behavior."""
        pass

    def train(self):
        self.logger(self.__class__.__name__)

        train_dataset, val_dataset, test_dataset = get_dataset(self.config.data)
        train_sampler = None
        val_sampler = None
        test_sampler = None
        if self.config.training.use_DDP:
            train_sampler = torch.utils.data.distributed.DistributedSampler(
                train_dataset
            )
            val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset)
            test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset)
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.config.data.train.batch_size,
                num_workers=8,
                drop_last=True,
                sampler=train_sampler,
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.data.val.batch_size,
                num_workers=8,
                drop_last=True,
                sampler=val_sampler,
            )
            DataLoader(
                test_dataset,
                batch_size=self.config.data.test.batch_size,
                num_workers=8,
                drop_last=False,
                sampler=test_sampler,
            )
        else:
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.config.data.train.batch_size,
                shuffle=self.config.data.train.shuffle,
                num_workers=8,
                drop_last=True,
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.data.val.batch_size,
                shuffle=self.config.data.val.shuffle,
                num_workers=8,
                drop_last=True,
            )
            DataLoader(
                test_dataset,
                batch_size=self.config.data.test.batch_size,
                shuffle=False,
                num_workers=8,
                drop_last=True,
            )

        epoch_length = len(train_loader)
        start_epoch = self.global_epoch
        self.logger(
            f"start training {self.config.model.model_name} on {self.config.data.dataset_name}, {len(train_loader)} iters per epoch"
        )

        try:
            accumulate_grad_batches = self.config.training.accumulate_grad_batches
            for epoch in range(start_epoch, self.config.training.n_epochs):
                if self.global_step > self.config.training.n_steps:
                    break

                if self.config.training.use_DDP:
                    train_sampler.set_epoch(epoch)
                    val_sampler.set_epoch(epoch)

                pbar = tqdm(
                    train_loader,
                    total=len(train_loader),
                    smoothing=0.01,
                    disable=not self.is_main_process,
                )
                self.global_epoch = epoch
                start_time = time.time()
                for train_batch in pbar:
                    self.global_step += 1
                    self.net.train()

                    losses = []
                    for i in range(len(self.optimizer)):
                        if self.use_amp:
                            with autocast("cuda"):
                                loss = self.loss_fn(
                                    net=self.net,
                                    batch=train_batch,
                                    epoch=epoch,
                                    step=self.global_step,
                                    opt_idx=i,
                                    stage="train",
                                )
                            self.scaler.scale(loss).backward()
                            if self.global_step % accumulate_grad_batches == 0:
                                self.scaler.step(self.optimizer[i])
                                self.scaler.update()
                                self.optimizer[i].zero_grad()
                                if self.scheduler is not None:
                                    self.scheduler[i].step(loss.detach())
                        else:
                            loss = self.loss_fn(
                                net=self.net,
                                batch=train_batch,
                                epoch=epoch,
                                step=self.global_step,
                                opt_idx=i,
                                stage="train",
                            )
                            loss.backward()
                            if self.global_step % accumulate_grad_batches == 0:
                                self.optimizer[i].step()
                                self.optimizer[i].zero_grad()
                                if self.scheduler is not None:
                                    self.scheduler[i].step(loss.detach())
                        if self.config.training.use_DDP:
                            dist.reduce(loss, dst=0, op=dist.ReduceOp.SUM)
                        losses.append(loss.detach().mean())

                    if (
                        self.use_ema
                        and self.global_step
                        % (self.update_ema_interval * accumulate_grad_batches)
                        == 0
                    ):
                        self.step_ema()

                    if len(self.optimizer) > 1:
                        pbar.set_description(
                            f"Epoch: [{epoch + 1} / {self.config.training.n_epochs}] "
                            f"iter: {self.global_step} loss-1: {losses[0]:.4f} loss-2: {losses[1]:.4f}"
                        )
                    else:
                        pbar.set_description(
                            f"Epoch: [{epoch + 1} / {self.config.training.n_epochs}] "
                            f"iter: {self.global_step} loss: {losses[0]:.4f}"
                        )

                    with torch.no_grad():
                        if self.global_step % 50 == 0:
                            val_batch = next(iter(val_loader))
                            self.validation_step(
                                val_batch=val_batch, epoch=epoch, step=self.global_step
                            )

                        if (
                            self.global_step
                            % int(self.config.training.sample_interval * epoch_length)
                            == 0
                        ) and self.is_main_process:
                            val_batch = next(iter(val_loader))
                            self.sample_step(
                                val_batch=val_batch, train_batch=train_batch
                            )
                            torch.cuda.empty_cache()

                end_time = time.time()
                elapsed_rounded = int(round(end_time - start_time))
                self.logger(
                    "training time: " + str(datetime.timedelta(seconds=elapsed_rounded))
                )

                if (epoch + 1) % self.config.training.validation_interval == 0 or (
                    epoch + 1
                ) == self.config.training.n_epochs:
                    with torch.no_grad():
                        self.logger("validating epoch...")
                        average_loss = self.validation_epoch(val_loader, epoch)
                        torch.cuda.empty_cache()
                        self.logger("validating epoch success")

                if (
                    (epoch + 1) % self.config.training.save_interval == 0
                    or (epoch + 1) == self.config.training.n_epochs
                    or self.global_step > self.config.training.n_steps
                ) and self.is_main_process:
                    with torch.no_grad():
                        self.logger("saving latest checkpoint...")
                        self.on_save_checkpoint(
                            self.net,
                            train_loader,
                            val_loader,
                            epoch,
                            self.global_step,
                        )
                        model_states, optimizer_scheduler_states = (
                            self.get_checkpoint_states(stage="epoch_end")
                        )

                        temp = 0
                        while temp < epoch + 1:
                            remove_file(
                                os.path.join(
                                    self.config.result.ckpt_path,
                                    f"latest_model_{temp}.pth",
                                )
                            )
                            remove_file(
                                os.path.join(
                                    self.config.result.ckpt_path,
                                    f"latest_optim_sche_{temp}.pth",
                                )
                            )
                            temp += 1
                        torch.save(
                            model_states,
                            os.path.join(
                                self.config.result.ckpt_path,
                                f"latest_model_{epoch + 1}.pth",
                            ),
                        )
                        torch.save(
                            optimizer_scheduler_states,
                            os.path.join(
                                self.config.result.ckpt_path,
                                f"latest_optim_sche_{epoch + 1}.pth",
                            ),
                        )
                        torch.save(
                            model_states,
                            os.path.join(
                                self.config.result.ckpt_path, "last_model.pth"
                            ),
                        )
                        torch.save(
                            optimizer_scheduler_states,
                            os.path.join(
                                self.config.result.ckpt_path, "last_optim_sche.pth"
                            ),
                        )

                        model_ckpt_name = f"top_model_epoch_{epoch + 1}.pth"
                        optim_sche_ckpt_name = f"top_optim_sche_epoch_{epoch + 1}.pth"

                        if self.config.args.save_top:
                            print("save top model start...")
                            top_key = "top"
                            if top_key not in self.topk_checkpoints:
                                print("top key not in topk_checkpoints")
                                self.topk_checkpoints[top_key] = {
                                    "loss": average_loss,
                                    "model_ckpt_name": model_ckpt_name,
                                    "optim_sche_ckpt_name": optim_sche_ckpt_name,
                                }

                                print(
                                    f"saving top checkpoint: average_loss={average_loss} epoch={epoch + 1}"
                                )
                                torch.save(
                                    model_states,
                                    os.path.join(
                                        self.config.result.ckpt_path,
                                        model_ckpt_name,
                                    ),
                                )
                                torch.save(
                                    optimizer_scheduler_states,
                                    os.path.join(
                                        self.config.result.ckpt_path,
                                        optim_sche_ckpt_name,
                                    ),
                                )
                            else:
                                if (
                                    average_loss
                                    < self.topk_checkpoints[top_key]["loss"]
                                ):
                                    print(
                                        "remove "
                                        + self.topk_checkpoints[top_key][
                                            "model_ckpt_name"
                                        ]
                                    )
                                    remove_file(
                                        os.path.join(
                                            self.config.result.ckpt_path,
                                            self.topk_checkpoints[top_key][
                                                "model_ckpt_name"
                                            ],
                                        )
                                    )
                                    remove_file(
                                        os.path.join(
                                            self.config.result.ckpt_path,
                                            self.topk_checkpoints[top_key][
                                                "optim_sche_ckpt_name"
                                            ],
                                        )
                                    )

                                    print(
                                        f"saving top checkpoint: average_loss={average_loss} epoch={epoch + 1}"
                                    )

                                    self.topk_checkpoints[top_key] = {
                                        "loss": average_loss,
                                        "model_ckpt_name": model_ckpt_name,
                                        "optim_sche_ckpt_name": optim_sche_ckpt_name,
                                    }

                                    torch.save(
                                        model_states,
                                        os.path.join(
                                            self.config.result.ckpt_path,
                                            model_ckpt_name,
                                        ),
                                    )
                                    torch.save(
                                        optimizer_scheduler_states,
                                        os.path.join(
                                            self.config.result.ckpt_path,
                                            optim_sche_ckpt_name,
                                        ),
                                    )
                if self.config.training.use_DDP:
                    dist.barrier()
        except BaseException as e:
            if self.is_main_process == 0:
                print("exception save model start....")
                print(self.__class__.__name__)
                model_states, optimizer_scheduler_states = self.get_checkpoint_states(
                    stage="exception"
                )
                torch.save(
                    model_states,
                    os.path.join(self.config.result.ckpt_path, "last_model.pth"),
                )
                torch.save(
                    optimizer_scheduler_states,
                    os.path.join(self.config.result.ckpt_path, "last_optim_sche.pth"),
                )

                print("exception save model success!")

            print("str(Exception):\t", str(Exception))
            print("str(e):\t\t", str(e))
            print("repr(e):\t", repr(e))
            print("traceback.print_exc():")
            traceback.print_exc()
            print(f"traceback.format_exc():\n{traceback.format_exc()}")

    @torch.no_grad()
    def test(self):
        train_dataset, val_dataset, test_dataset = get_dataset(self.config.data)
        if test_dataset is None:
            test_dataset = val_dataset
        if self.config.training.use_DDP:
            test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset)
            test_loader = DataLoader(
                test_dataset,
                batch_size=self.config.data.test.batch_size,
                shuffle=False,
                num_workers=1,
                drop_last=True,
                sampler=test_sampler,
            )
        else:
            test_loader = DataLoader(
                test_dataset,
                batch_size=self.config.data.test.batch_size,
                shuffle=False,
                num_workers=1,
                drop_last=True,
            )

        if self.use_ema:
            self.apply_ema()

        self.net.eval()
        if self.config.args.sample_to_eval:
            sample_path = self.config.result.sample_to_eval_path
            if self.config.training.use_DDP:
                self.sample_to_eval(self.net.module, test_loader, sample_path)
            else:
                self.sample_to_eval(self.net, test_loader, sample_path)
        else:
            test_iter = iter(test_loader)
            for i in tqdm(range(1), initial=0, dynamic_ncols=True, smoothing=0.01):
                test_batch = next(test_iter)
                sample_path = os.path.join(self.config.result.sample_path, str(i))
                if self.config.training.use_DDP:
                    self.sample(self.net.module, test_batch, sample_path, stage="test")
                else:
                    self.sample(self.net, test_batch, sample_path, stage="test")
