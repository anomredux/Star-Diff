"""Tests for RDDM schedule generation and buffer properties."""

from model.star_diff.model import gen_coefficients


class TestGenCoefficients:
    def test_decreased_sums_to_scale(self):
        coeffs = gen_coefficients(1000, "decreased", 1.0)
        assert abs(coeffs.sum().item() - 1.0) < 1e-9

    def test_increased_sums_to_scale(self):
        coeffs = gen_coefficients(1000, "increased", 1.0)
        assert abs(coeffs.sum().item() - 1.0) < 1e-9

    def test_decreased_is_monotonically_decreasing(self):
        coeffs = gen_coefficients(100, "decreased", 1.0)
        assert (coeffs[1:] - coeffs[:-1] <= 1e-15).all()

    def test_increased_is_monotonically_increasing(self):
        coeffs = gen_coefficients(100, "increased", 1.0)
        assert (coeffs[1:] - coeffs[:-1] >= -1e-15).all()

    def test_custom_sum_scale(self):
        coeffs = gen_coefficients(100, "increased", 0.5)
        assert abs(coeffs.sum().item() - 0.5) < 1e-9

    def test_all_positive(self):
        for sched in ["decreased", "increased"]:
            coeffs = gen_coefficients(100, sched, 1.0)
            assert (coeffs > 0).all()

    def test_single_timestep(self):
        coeffs = gen_coefficients(1, "decreased", 1.0)
        assert len(coeffs) == 1
        assert abs(coeffs[0].item() - 1.0) < 1e-9


class TestScheduleRegistration:
    def test_alphas_cumsum_reaches_one(self, small_model):
        assert abs(small_model.alphas_cumsum[-1].item() - 1.0) < 0.01

    def test_alphas_cumsum_starts_near_zero(self, small_model):
        assert small_model.alphas_cumsum[0] > 0

    def test_betas_cumsum_monotonic(self, small_model):
        assert (small_model.betas_cumsum[1:] - small_model.betas_cumsum[:-1] >= 0).all()

    def test_alphas_cumsum_monotonic(self, small_model):
        assert (
            small_model.alphas_cumsum[1:] - small_model.alphas_cumsum[:-1] >= 0
        ).all()

    def test_posterior_variance_non_negative(self, small_model):
        assert (small_model.posterior_variance >= 0).all()

    def test_posterior_variance_zero_at_t0(self, small_model):
        assert small_model.posterior_variance[0] == 0
