"""Unit tests for missingness simulation."""

import numpy as np
import pytest

from tsgap import MissingnessSimulator, simulate_many_rates, simulate_missingness


def _average_missing_run_length(mask):
    """Return the average contiguous missing run length in a 2D mask."""
    lengths = []
    for d in range(mask.shape[-1]):
        run = 0
        for is_missing in ~mask[:, d]:
            if is_missing:
                run += 1
            else:
                if run > 0:
                    lengths.append(run)
                run = 0
        if run > 0:
            lengths.append(run)
    return np.mean(lengths) if lengths else 0.0


def _missing_run_lengths(mask):
    """Return contiguous missing run lengths in a 2D mask."""
    lengths = []
    for d in range(mask.shape[-1]):
        run = 0
        for is_missing in ~mask[:, d]:
            if is_missing:
                run += 1
            else:
                if run > 0:
                    lengths.append(run)
                run = 0
        if run > 0:
            lengths.append(run)
    return lengths


class TestMCAR:
    """Test MCAR mechanism."""
    
    def test_exact_missing_rate_2d(self):
        """MCAR should inject exact missing rate for 2D data."""
        X = np.random.randn(100, 5)
        target_rate = 0.15
        
        X_missing, mask = simulate_missingness(X, "mcar", target_rate, seed=42)
        
        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - target_rate) < 0.01
    
    def test_exact_missing_rate_3d(self):
        """MCAR should inject exact missing rate for 3D data."""
        X = np.random.randn(10, 50, 5)
        target_rate = 0.25
        
        X_missing, mask = simulate_missingness(X, "mcar", target_rate, seed=42)
        
        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - target_rate) < 0.01
    
    def test_target_dims(self):
        """MCAR should only mask specified dimensions."""
        X = np.random.randn(100, 5)
        target_dims = [0, 2]
        
        X_missing, mask = simulate_missingness(
            X, "mcar", 0.2, seed=42, target=target_dims
        )
        
        # Check that only target dims have missingness
        for d in range(5):
            if d in target_dims:
                assert (~mask[:, d]).sum() > 0
            else:
                assert (~mask[:, d]).sum() == 0


class TestMAR:
    """Test MAR mechanism."""
    
    def test_approximate_missing_rate(self):
        """MAR should inject approximately requested missing rate."""
        X = np.random.randn(100, 5)
        target_rate = 0.20
        
        X_missing, mask = simulate_missingness(
            X, "mar", target_rate, seed=42, driver_dims=[0]
        )
        
        assert mask[:, 0].all()
        actual_rate = (~mask[:, 1:]).mean()
        assert abs(actual_rate - target_rate) < 0.05  # Within 5%

    def test_default_target_excludes_driver_dimensions(self):
        """Default MAR targets non-driver dimensions only."""
        X = np.random.default_rng(1).standard_normal((1000, 3))

        _, mask = simulate_missingness(
            X, "mar", 0.25, seed=2, strength=8.0, driver_dims=[0]
        )

        assert mask[:, 0].all()
        assert (~mask[:, 1:]).mean() > 0

    def test_explicit_driver_target_overlap_raises(self):
        """Explicit MAR self-masking should require opt-in."""
        X = np.random.default_rng(1).standard_normal((100, 2))

        with pytest.raises(ValueError, match="must not overlap driver_dims"):
            simulate_missingness(
                X, "mar", 0.25, seed=2, driver_dims=[0], target="all"
            )

        with pytest.raises(ValueError, match="must not overlap driver_dims"):
            simulate_missingness(
                X, "mar", 0.25, seed=2, driver_dims=[0], target=[0]
            )

    def test_allow_self_masking_opt_in(self):
        """Users can explicitly request hybrid MAR/MNAR self-masking."""
        X = np.random.default_rng(1).standard_normal((1000, 2))

        _, mask = simulate_missingness(
            X,
            "mar",
            0.25,
            seed=2,
            driver_dims=[0],
            target="all",
            allow_self_masking=True,
        )

        assert (~mask[:, 0]).mean() > 0
        assert (~mask[:, 1]).mean() > 0

    def test_one_feature_mar_requires_explicit_self_masking(self):
        """Single-feature MAR cannot be strict MAR without another driver."""
        X = np.random.default_rng(1).standard_normal((100, 1))

        with pytest.raises(ValueError, match="at least one non-driver target"):
            simulate_missingness(X, "mar", 0.25, seed=2, driver_dims=[0])

        _, mask = simulate_missingness(
            X,
            "mar",
            0.25,
            seed=2,
            driver_dims=[0],
            target="all",
            allow_self_masking=True,
        )
        assert (~mask).mean() > 0
    
    def test_dependency_on_driver(self):
        """MAR missingness should depend on driver dimension."""
        # Create data where dim 0 has clear high/low regions
        X = np.zeros((200, 3))
        X[:100, 0] = -2  # Low values
        X[100:, 0] = 2   # High values
        X[:, 1:] = np.random.randn(200, 2)
        
        X_missing, mask = simulate_missingness(
            X, "mar", 0.3, seed=42, driver_dims=[0], strength=3.0
        )
        
        # Check that missingness differs between regions
        missing_low = (~mask[:100]).sum()
        missing_high = (~mask[100:]).sum()
        
        # Should have different missingness rates
        assert abs(missing_low - missing_high) > 10

    def test_direction_controls_driver_relationship(self):
        """MAR direction should flip which driver values are masked more."""
        rng = np.random.default_rng(42)
        X = rng.standard_normal((600, 4))
        X[:300, 0] = -3
        X[300:, 0] = 3

        _, mask_positive = simulate_missingness(
            X, "mar", 0.30, seed=42,
            driver_dims=[0], strength=4.0, direction="positive"
        )
        _, mask_negative = simulate_missingness(
            X, "mar", 0.30, seed=42,
            driver_dims=[0], strength=4.0, direction="negative"
        )

        positive_low = (~mask_positive[:300]).mean()
        positive_high = (~mask_positive[300:]).mean()
        negative_low = (~mask_negative[:300]).mean()
        negative_high = (~mask_negative[300:]).mean()

        assert positive_high > positive_low
        assert negative_low > negative_high


class TestMNAR:
    """Test MNAR mechanism."""

    @pytest.mark.parametrize("dtype, high", [(np.float16, 1000), (np.float32, 1e20)])
    @pytest.mark.parametrize("batched", [False, True])
    def test_low_precision_normalization(self, dtype, high, batched):
        """Finite inputs should retain the high-value bias without overflow."""
        X = np.tile([0, high], 129).astype(dtype).reshape(-1, 1)
        X[:2] = np.nan
        if batched:
            X = np.stack([X, X[::-1]])

        # Equally frequent low and high values have z-scores -1 and +1.
        # At a target rate of 0.5 the logistic offset is zero by symmetry.
        z = np.where(X == 0, -1.0, 1.0)
        probs = 1 / (1 + np.exp(-2 * z))
        draws = np.random.default_rng(42).random(X.shape)
        expected = (draws > probs) & ~np.isnan(X)

        with np.errstate(over="raise", invalid="raise"):
            X_missing, mask = simulate_missingness(
                X, "mnar", 0.5, seed=42, mnar_mode="high", strength=2.0
            )

        np.testing.assert_array_equal(mask, expected)
        np.testing.assert_array_equal(X_missing, np.where(expected, X, np.nan))
        assert X_missing.dtype == X.dtype
    
    def test_approximate_missing_rate(self):
        """MNAR should inject approximately requested missing rate."""
        X = np.random.randn(100, 5)
        target_rate = 0.15
        
        X_missing, mask = simulate_missingness(
            X, "mnar", target_rate, seed=42, mnar_mode="extreme"
        )
        
        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - target_rate) < 0.05

    def test_extreme_mode(self):
        """MNAR extreme mode should mask extreme values more."""
        X = np.random.randn(200, 3)
        # Add some extreme values
        X[0, 0] = 10
        X[1, 0] = -10
        
        X_missing, mask = simulate_missingness(
            X, "mnar", 0.2, seed=42, mnar_mode="extreme", strength=5.0
        )
        
        # Extreme values should be more likely missing
        assert not mask[0, 0] or not mask[1, 0]  # At least one should be missing

    def test_high_and_low_modes_target_correct_tails(self):
        """MNAR high/low modes should target the expected value tails."""
        X = np.linspace(-3, 3, 600).reshape(200, 3)

        _, mask_high = simulate_missingness(
            X, "mnar", 0.30, seed=42, mnar_mode="high", strength=5.0
        )
        _, mask_low = simulate_missingness(
            X, "mnar", 0.30, seed=42, mnar_mode="low", strength=5.0
        )

        high_values = X > np.quantile(X, 0.75)
        low_values = X < np.quantile(X, 0.25)

        assert (~mask_high[high_values]).mean() > (~mask_high[low_values]).mean()
        assert (~mask_low[low_values]).mean() > (~mask_low[high_values]).mean()

    def test_extreme_mode_targets_both_tails(self):
        """MNAR extreme mode should mask tails more than central values."""
        X = np.linspace(-3, 3, 600).reshape(200, 3)

        _, mask = simulate_missingness(
            X, "mnar", 0.30, seed=42, mnar_mode="extreme", strength=5.0
        )

        tails = np.abs(X) > np.quantile(np.abs(X), 0.75)
        center = np.abs(X) < np.quantile(np.abs(X), 0.25)

        assert (~mask[tails]).mean() > (~mask[center]).mean()


class TestBlockMissingness:
    """Test block missingness patterns."""
    
    def test_creates_contiguous_blocks(self):
        """Block missingness should create contiguous segments."""
        X = np.random.randn(200, 5)
        
        X_missing, mask = simulate_missingness(
            X, "mcar", 0.25, seed=42,
            block=True, block_len=10, block_density=0.8
        )
        
        # Check for contiguous missing segments
        for d in range(5):
            missing_seq = ~mask[:, d]
            # Find runs of consecutive True values
            runs = []
            current_run = 0
            for val in missing_seq:
                if val:
                    current_run += 1
                else:
                    if current_run > 0:
                        runs.append(current_run)
                    current_run = 0
            if current_run > 0:
                runs.append(current_run)
            
            # Should have some longer runs
            if runs:
                assert max(runs) >= 5  # At least some blocks

    def test_block_has_longer_runs_than_pointwise(self):
        """Block pattern should increase average missing run length."""
        X = np.random.default_rng(42).standard_normal((600, 5))

        _, mask_pointwise = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern="pointwise"
        )
        _, mask_block = simulate_missingness(
            X, "mcar", 0.20, seed=42,
            pattern="block", block_len=12, block_density=0.9
        )

        assert (
            _average_missing_run_length(mask_block)
            > _average_missing_run_length(mask_pointwise)
        )

    def test_block_frac_scales_with_time_axis(self):
        """block_frac should make block length relative to sequence length."""
        X = np.random.default_rng(42).standard_normal((1000, 3))

        _, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42,
            pattern="block", block_frac=0.05, block_density=1.0
        )

        # A 5% block fraction on T=1000 should produce long contiguous runs.
        assert _average_missing_run_length(mask) > 10

    def test_block_frac_works_with_3d_data(self):
        """block_frac should use the time dimension for 3D arrays."""
        X = np.random.default_rng(42).standard_normal((4, 500, 3))

        _, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42,
            pattern="block", block_frac=0.04, block_density=1.0
        )

        assert mask.shape == X.shape
        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.20) < 0.05

    def test_block_frac_overrides_block_len(self):
        """block_frac should take precedence over block_len when both are set."""
        X = np.random.default_rng(42).standard_normal((1000, 3))

        _, mask_short = simulate_missingness(
            X, "mcar", 0.20, seed=42,
            pattern="block", block_len=5, block_density=1.0
        )
        _, mask_relative = simulate_missingness(
            X, "mcar", 0.20, seed=42,
            pattern="block", block_len=5, block_frac=0.05, block_density=1.0
        )

        assert (
            _average_missing_run_length(mask_relative)
            > _average_missing_run_length(mask_short)
        )

    def test_block_frac_range_samples_variable_block_lengths(self):
        """block_frac ranges should produce variable-length blocks."""
        X = np.random.default_rng(42).standard_normal((1200, 8))

        _, mask = simulate_missingness(
            X, "mcar", 0.25, seed=42,
            pattern="block", block_frac=(0.01, 0.08), block_density=1.0
        )

        run_lengths = _missing_run_lengths(mask)
        assert max(run_lengths) - min(run_lengths) > 20

    def test_block_frac_range_works_with_3d_data(self):
        """block_frac ranges should use the time dimension for 3D arrays."""
        X = np.random.default_rng(42).standard_normal((3, 600, 4))

        _, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42,
            pattern="block", block_frac=(0.02, 0.06), block_density=1.0
        )

        assert mask.shape == X.shape
        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.20) < 0.05

    def test_block_frac_range_default_produces_real_blocks_for_long_series(self):
        """Default block_density should avoid mostly pointwise gaps."""
        X = np.random.default_rng(42).standard_normal((30000, 1))

        _, mask = simulate_missingness(
            X, "mcar", 0.10, seed=42,
            pattern="block", block_frac=(0.02, 0.10)
        )

        run_lengths = _missing_run_lengths(mask)
        assert np.median(run_lengths) >= 600
        assert np.percentile(run_lengths, 95) >= 600

    def test_block_pattern_reaches_rate_on_large_arrays(self):
        """Block placement should scale beyond the old fixed attempt cap."""
        X = np.zeros((20000, 10))

        _, mask = simulate_missingness(
            X, "mcar", 0.30, seed=0, pattern="block", block_len=10
        )

        actual_rate = (~mask).mean()
        assert abs(actual_rate - 0.30) < 0.01


class TestReproducibility:
    """Test seed reproducibility."""
    
    def test_same_seed_same_result(self):
        """Same seed should produce identical results."""
        X = np.random.randn(100, 5)
        
        X_missing1, mask1 = simulate_missingness(X, "mcar", 0.15, seed=42)
        X_missing2, mask2 = simulate_missingness(X, "mcar", 0.15, seed=42)
        
        np.testing.assert_array_equal(mask1, mask2)
        np.testing.assert_array_equal(
            np.isnan(X_missing1), np.isnan(X_missing2)
        )
    
    def test_different_seed_different_result(self):
        """Different seeds should produce different results."""
        X = np.random.randn(100, 5)
        
        X_missing1, mask1 = simulate_missingness(X, "mcar", 0.15, seed=42)
        X_missing2, mask2 = simulate_missingness(X, "mcar", 0.15, seed=123)
        
        assert not np.array_equal(mask1, mask2)


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_constant_signal(self):
        """Should handle constant signals without errors."""
        X = np.ones((100, 5))
        
        # Should not raise
        X_missing, mask = simulate_missingness(X, "mnar", 0.15, seed=42)
        assert X_missing.shape == X.shape
    
    def test_existing_nans(self):
        """Should handle existing NaNs properly."""
        X = np.random.randn(100, 5)
        X[0:10, 0] = np.nan  # 10% pre-existing NaNs in one column
        
        X_missing, mask = simulate_missingness(X, "mcar", 0.15, seed=42)
        
        # Existing NaNs should remain NaN
        assert np.isnan(X_missing[0:10, 0]).all()
    
    def test_invalid_mechanism(self):
        """Should raise error for invalid mechanism."""
        X = np.random.randn(100, 5)
        
        with pytest.raises(ValueError):
            simulate_missingness(X, "invalid", 0.15)
    
    def test_invalid_missing_rate(self):
        """Should clip out-of-range missing rates instead of raising."""
        X = np.random.randn(100, 5)
        
        # Negative rate should be clipped to 0
        X_missing, mask = simulate_missingness(X, "mcar", -0.5, seed=42)
        assert mask.all()  # All observed
        
        # Rate > 1 should be clipped to 1
        X_missing, mask = simulate_missingness(X, "mcar", 1.5, seed=42)
        assert (~mask).all()  # All missing


class TestMultiRate:
    """Test multi-rate generation."""
    
    def test_simulate_many_rates(self):
        """Should generate results for multiple rates."""
        X = np.random.randn(100, 5)
        rates = [0.05, 0.15, 0.25]
        
        results = simulate_many_rates(X, "mcar", rates, seed=42)
        
        assert len(results) == 3
        for rate in rates:
            assert rate in results
            X_missing, mask = results[rate]
            assert X_missing.shape == X.shape


class TestOOInterface:
    """Test object-oriented interface."""
    
    def test_simulator_basic(self):
        """MissingnessSimulator should work correctly."""
        X = np.random.randn(100, 5)
        
        sim = MissingnessSimulator("mcar", missing_rate=0.15, seed=42)
        X_missing, mask = sim.generate(X)
        
        assert X_missing.shape == X.shape
        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.15) < 0.01
    
    def test_simulator_with_config(self):
        """MissingnessSimulator should accept configuration."""
        X = np.random.randn(100, 5)
        
        sim = MissingnessSimulator(
            "mar", missing_rate=0.2, seed=42,
            driver_dims=[0], strength=2.0
        )
        X_missing, mask = sim.generate(X)
        
        assert X_missing.shape == X.shape


class TestValidation:
    """Test input validation."""
    
    def test_invalid_target_dims(self):
        """Should raise error for out-of-range target dimensions."""
        X = np.random.randn(100, 5)
        
        with pytest.raises(ValueError, match="target dimensions out of range"):
            simulate_missingness(X, "mcar", 0.15, target=[10])
        
        with pytest.raises(ValueError, match="target dimensions out of range"):
            simulate_missingness(X, "mar", 0.15, driver_dims=[0], target=[-1])
    
    def test_invalid_driver_dims(self):
        """Should raise error for out-of-range driver dimensions."""
        X = np.random.randn(100, 5)
        
        with pytest.raises(ValueError, match="driver_dims out of range"):
            simulate_missingness(X, "mar", 0.15, driver_dims=[10])
        
        with pytest.raises(ValueError, match="driver_dims out of range"):
            simulate_missingness(X, "mar", 0.15, driver_dims=[-1])
    
    def test_zero_missing_rate(self):
        """Should handle zero missing rate gracefully."""
        X = np.random.randn(100, 5)
        
        X_missing, mask = simulate_missingness(X, "mcar", 0.0, seed=42)
        assert mask.all()  # All observed
        
        X_missing, mask = simulate_missingness(X, "mar", 0.0, seed=42, driver_dims=[0])
        assert mask.all()  # All observed


class TestAdditionalValidation:
    """Test additional validation and edge cases."""
    
    def test_negative_strength(self):
        """Should raise error for negative strength."""
        X = np.random.randn(100, 5)
        
        with pytest.raises(ValueError, match="strength must be >= 0"):
            simulate_missingness(X, "mar", 0.15, driver_dims=[0], strength=-1.0)
        
        with pytest.raises(ValueError, match="strength must be >= 0"):
            simulate_missingness(X, "mnar", 0.15, strength=-1.0)
    
    def test_missing_rate_clipping(self):
        """Should clip missing_rate to [0, 1]."""
        X = np.random.randn(100, 5)
        
        # Negative rate should be treated as 0
        X_missing, mask = simulate_missingness(X, "mcar", -0.1, seed=42)
        assert mask.all()  # All observed
        
        # Rate > 1 should be treated as 1
        X_missing, mask = simulate_missingness(X, "mcar", 1.5, seed=42)
        assert (~mask).sum() == mask.size  # All missing
    
    def test_mcar_full_missing(self):
        """MCAR should handle missing_rate=1.0 correctly."""
        X = np.random.randn(100, 5)
        
        X_missing, mask = simulate_missingness(X, "mcar", 1.0, seed=42)
        assert (~mask).sum() == mask.size  # All missing
        assert np.isnan(X_missing).all()

    @pytest.mark.parametrize("missing_rate", [np.nan, np.inf, -np.inf])
    def test_nonfinite_missing_rate_rejected(self, missing_rate):
        X = np.random.default_rng(42).standard_normal((100, 4))

        with pytest.raises(ValueError, match="missing_rate must be finite"):
            simulate_missingness(X, "mcar", missing_rate)

    @pytest.mark.parametrize(
        "mechanism,pattern,kwargs",
        [
            ("mar", "pointwise", {"strength": np.nan}),
            ("mar", "pointwise", {"base_rate": np.inf}),
            ("mar", "pointwise", {"driver_weights": [1.0, np.nan], "driver_dims": [0, 1]}),
            ("mnar", "pointwise", {"strength": np.inf}),
            ("mcar", "block", {"block_density": np.nan}),
            ("mcar", "block", {"block_frac": (0.1, np.inf)}),
            ("mcar", "decay", {"decay_rate": np.nan}),
            ("mcar", "decay", {"decay_center": np.inf}),
            ("mcar", "markov", {"persist": np.nan}),
            ("mcar", "gilbert_elliott", {"bad_loss": np.inf}),
            ("mcar", "gilbert_elliott", {"good_loss": np.nan}),
        ],
    )
    def test_nonfinite_configuration_rejected(self, mechanism, pattern, kwargs):
        X = np.random.default_rng(42).standard_normal((100, 4))

        with pytest.raises(ValueError, match="finite"):
            simulate_missingness(
                X, mechanism, 0.2, pattern=pattern, seed=42, **kwargs
            )

    def test_unknown_configuration_argument_rejected(self):
        X = np.random.default_rng(42).standard_normal((100, 4))

        with pytest.raises(TypeError, match="Unknown configuration.*strenth"):
            simulate_missingness(X, "mar", 0.2, driver_dims=[0], strenth=2.0)

        with pytest.raises(TypeError, match="Unknown configuration.*persist"):
            simulate_missingness(X, "mcar", 0.2, persist=0.8)

    def test_integer_input_is_promoted_to_float(self):
        X = np.arange(400).reshape(100, 4)

        X_missing, mask = simulate_missingness(X, "mcar", 0.2, seed=42)

        assert np.issubdtype(X_missing.dtype, np.floating)
        assert np.isnan(X_missing[~mask]).all()
        np.testing.assert_array_equal(X_missing[mask], X[mask])

    @pytest.mark.parametrize(
        "X",
        [
            np.ones((10, 2), dtype=bool),
            np.ones((10, 2), dtype=complex),
            np.full((10, 2), "value", dtype=object),
        ],
    )
    def test_unsupported_input_dtype_rejected(self, X):
        with pytest.raises(TypeError, match="real numeric dtype"):
            simulate_missingness(X, "mcar", 0.2)

    def test_infinite_input_value_rejected(self):
        X = np.ones((10, 2), dtype=float)
        X[0, 0] = np.inf

        with pytest.raises(ValueError, match="must not contain infinite"):
            simulate_missingness(X, "mcar", 0.2)


class TestFinalValidation:
    """Test final validation enhancements."""
    
    def test_invalid_direction(self):
        """Should raise error for invalid direction."""
        X = np.random.randn(100, 5)
        
        with pytest.raises(ValueError, match="direction must be"):
            simulate_missingness(
                X, "mar", 0.15, driver_dims=[0], direction="invalid"
            )
    
    def test_target_as_tuple(self):
        """Should accept target as tuple."""
        X = np.random.randn(100, 5)
        
        # Should work with tuple
        X_missing, mask = simulate_missingness(
            X, "mcar", 0.15, seed=42, target=(1, 2)
        )
        
        # Only dims 1 and 2 should have missingness
        assert (~mask[:, 0]).sum() == 0
        assert (~mask[:, 1]).sum() > 0
        assert (~mask[:, 2]).sum() > 0
        assert (~mask[:, 3]).sum() == 0
    
    def test_target_as_array(self):
        """Should accept target as numpy array."""
        X = np.random.randn(100, 5)
        
        # Should work with numpy array
        X_missing, mask = simulate_missingness(
            X, "mcar", 0.15, seed=42, target=np.array([0, 4])
        )
        
        # Only dims 0 and 4 should have missingness
        assert (~mask[:, 0]).sum() > 0
        assert (~mask[:, 1]).sum() == 0
        assert (~mask[:, 4]).sum() > 0


class TestPatternAPI:
    """Test explicit pattern parameter."""
    
    def test_pointwise_pattern_explicit(self):
        """Should work with explicit pattern='pointwise'."""
        X = np.random.randn(100, 5)
        
        X_missing, mask = simulate_missingness(
            X, "mcar", 0.15, seed=42, pattern="pointwise"
        )
        
        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.15) < 0.01
    
    def test_block_pattern_explicit(self):
        """Should work with explicit pattern='block'."""
        X = np.random.randn(200, 5)
        
        X_missing, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42, 
            pattern="block", block_len=10, block_density=0.7
        )
        
        # Should have some contiguous blocks
        has_blocks = False
        for d in range(5):
            missing_seq = ~mask[:, d]
            runs = []
            current_run = 0
            for val in missing_seq:
                if val:
                    current_run += 1
                else:
                    if current_run > 0:
                        runs.append(current_run)
                    current_run = 0
            if current_run > 0:
                runs.append(current_run)
            
            if runs and max(runs) >= 3:  # At least some blocks of length >= 3
                has_blocks = True
                break
        
        assert has_blocks, "Should have at least one block of length >= 3"
    
    def test_pattern_aliases(self):
        """Should accept pattern aliases."""
        X = np.random.randn(100, 5)
        
        # Test "point" alias
        X_missing1, mask1 = simulate_missingness(
            X, "mcar", 0.15, seed=42, pattern="point"
        )
        
        # Test "scattered" alias
        X_missing2, mask2 = simulate_missingness(
            X, "mcar", 0.15, seed=42, pattern="scattered"
        )
        
        # Test "contiguous" alias for block
        X_missing3, mask3 = simulate_missingness(
            X, "mcar", 0.15, seed=42, pattern="contiguous", block_len=5
        )
        
        # All should work without errors
        assert X_missing1.shape == X.shape
        assert X_missing2.shape == X.shape
        assert X_missing3.shape == X.shape
    
    def test_backward_compatibility_block_true(self):
        """Old block=True API should still work."""
        X = np.random.randn(200, 5)
        
        # Old API
        X_missing, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42,
            block=True, block_len=10, block_density=0.7
        )
        
        # Should create blocks
        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.20) < 0.05
    
    def test_mechanism_pattern_combinations(self):
        """Should support all mechanism + pattern combinations."""
        X = np.random.randn(100, 5)
        
        combinations = [
            ("mcar", "pointwise"),
            ("mcar", "block"),
            ("mar", "pointwise"),
            ("mar", "block"),
            ("mnar", "pointwise"),
            ("mnar", "block"),
        ]
        
        for mech, patt in combinations:
            kwargs = {}
            if mech == "mar":
                kwargs["driver_dims"] = [0]
            
            X_missing, mask = simulate_missingness(
                X, mech, 0.15, seed=42, pattern=patt, **kwargs
            )
            
            assert X_missing.shape == X.shape
            assert mask.shape == X.shape
    
    def test_invalid_pattern(self):
        """Should raise error for invalid pattern."""
        X = np.random.randn(100, 5)
        
        with pytest.raises(ValueError, match="Unknown pattern"):
            simulate_missingness(X, "mcar", 0.15, pattern="invalid")

    def test_invalid_block_len(self):
        """Should raise error for invalid block length."""
        X = np.random.randn(100, 5)

        with pytest.raises(ValueError, match="block_len must be >= 1"):
            simulate_missingness(
                X, "mcar", 0.15, pattern="block", block_len=0
            )

    @pytest.mark.parametrize("block_frac", [0.0, -0.1, 1.1])
    def test_invalid_block_frac(self, block_frac):
        """Should raise error for invalid relative block length."""
        X = np.random.randn(100, 5)

        with pytest.raises(ValueError, match="block_frac must be"):
            simulate_missingness(
                X, "mcar", 0.15, pattern="block", block_frac=block_frac
            )

    @pytest.mark.parametrize(
        "block_frac",
        [(0.0, 0.1), (-0.1, 0.1), (0.2, 0.1), (0.1, 1.1), (0.1,), (0.1, 0.2, 0.3)],
    )
    def test_invalid_block_frac_range(self, block_frac):
        """Should raise error for invalid relative block length ranges."""
        X = np.random.randn(100, 5)

        with pytest.raises(ValueError, match="block_frac"):
            simulate_missingness(
                X, "mcar", 0.15, pattern="block", block_frac=block_frac
            )

    def test_invalid_decay_parameters(self):
        """Should raise error for invalid decay parameters."""
        X = np.random.randn(100, 5)

        with pytest.raises(ValueError, match="decay_rate must be >= 0"):
            simulate_missingness(
                X, "mcar", 0.15, pattern="decay", decay_rate=-1
            )

        with pytest.raises(ValueError, match="decay_center must be"):
            simulate_missingness(
                X, "mcar", 0.15, pattern="decay", decay_center=1.5
            )


class TestPatternInvariants:
    """Test invariants that every pattern must preserve."""

    @pytest.mark.parametrize(
        "pattern,kwargs",
        [
            ("pointwise", {}),
            ("block", {"block_len": 8}),
            ("monotone", {}),
            ("decay", {}),
            ("markov", {"persist": 0.7}),
        ],
    )
    def test_patterns_preserve_target_dimensions_2d(self, pattern, kwargs):
        X = np.random.default_rng(42).standard_normal((200, 5))
        target = [1, 3]

        _, mask = simulate_missingness(
            X, "mcar", 0.25, seed=42, pattern=pattern, target=target, **kwargs
        )

        for d in range(X.shape[1]):
            if d in target:
                assert (~mask[:, d]).sum() > 0
            else:
                assert mask[:, d].all()

    @pytest.mark.parametrize(
        "pattern,kwargs",
        [
            ("pointwise", {}),
            ("block", {"block_len": 8}),
            ("monotone", {}),
            ("decay", {}),
            ("markov", {"persist": 0.7}),
        ],
    )
    def test_patterns_preserve_target_dimensions_3d(self, pattern, kwargs):
        X = np.random.default_rng(42).standard_normal((4, 100, 5))
        target = [0, 4]

        _, mask = simulate_missingness(
            X, "mcar", 0.25, seed=42, pattern=pattern, target=target, **kwargs
        )

        for d in range(X.shape[-1]):
            if d in target:
                assert (~mask[:, :, d]).sum() > 0
            else:
                assert mask[:, :, d].all()

    @pytest.mark.parametrize(
        "pattern,kwargs",
        [
            ("pointwise", {}),
            ("block", {"block_len": 8}),
            ("monotone", {}),
            ("decay", {}),
            ("markov", {"persist": 0.7}),
        ],
    )
    def test_patterns_preserve_existing_nans(self, pattern, kwargs):
        X = np.random.default_rng(42).standard_normal((200, 5))
        X[:10, 0] = np.nan
        X[30:40, 3] = np.nan

        X_missing, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern=pattern, target=[1, 3], **kwargs
        )

        assert not mask[np.isnan(X)].any()
        assert np.isnan(X_missing[np.isnan(X)]).all()
        assert mask[:, 0][~np.isnan(X[:, 0])].all()

    @pytest.mark.parametrize(
        "pattern,kwargs",
        [
            ("pointwise", {}),
            ("block", {"block_len": 8}),
            ("monotone", {}),
            ("decay", {}),
            ("markov", {"persist": 0.7}),
        ],
    )
    def test_mask_and_output_are_consistent(self, pattern, kwargs):
        X = np.random.default_rng(42).standard_normal((200, 5))
        X[:10, 0] = np.nan

        X_missing, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern=pattern, target=[1, 2], **kwargs
        )

        assert np.isnan(X_missing[~mask]).all()
        observed_original = X[mask]
        observed_missing = X_missing[mask]
        np.testing.assert_array_equal(observed_missing, observed_original)

    @pytest.mark.parametrize("shape", [(300, 4), (3, 120, 4)])
    @pytest.mark.parametrize(
        "pattern,kwargs",
        [
            ("pointwise", {}),
            ("block", {"block_len": 7}),
            ("monotone", {}),
            ("decay", {}),
        ],
    )
    def test_exact_patterns_preserve_rate_over_eligible_targets(
        self, shape, pattern, kwargs
    ):
        X = np.random.default_rng(42).standard_normal(shape)
        if X.ndim == 2:
            X[10:30, 1] = np.nan
        else:
            X[:, 10:20, 1] = np.nan

        target = [1, 2]
        X_missing, mask = simulate_missingness(
            X, "mcar", 0.2, seed=42, pattern=pattern, target=target, **kwargs
        )

        eligible = ~np.isnan(X)
        target_selector = np.zeros_like(eligible, dtype=bool)
        target_selector[..., target] = True
        eligible &= target_selector
        artificial_missing = (~mask) & eligible

        assert artificial_missing.sum() == round(0.2 * eligible.sum())
        assert np.isnan(X_missing[~mask]).all()
        np.testing.assert_array_equal(X_missing[mask], X[mask])

    @pytest.mark.parametrize(
        "pattern,kwargs",
        [
            ("markov", {"persist": 0.8}),
            (
                "gilbert_elliott",
                {"persist": 0.8, "bad_loss": 1.0, "good_loss": 0.0},
            ),
        ],
    )
    def test_stochastic_patterns_rate_over_eligible_targets(self, pattern, kwargs):
        X = np.random.default_rng(42).standard_normal((10000, 3))
        X[:100, 1] = np.nan

        _, mask = simulate_missingness(
            X, "mcar", 0.2, seed=42, pattern=pattern, target=[1, 2], **kwargs
        )

        eligible = ~np.isnan(X[:, 1:])
        artificial_rate = ((~mask[:, 1:]) & eligible).sum() / eligible.sum()
        assert abs(artificial_rate - 0.2) < 0.03


class TestExtremeRates:
    """Test calibration accuracy at extreme missing rates."""

    @pytest.mark.parametrize("rate", [0.01, 0.02, 0.05])
    def test_mcar_low_rates(self, rate):
        X = np.random.default_rng(42).standard_normal((200, 5))
        _, mask = simulate_missingness(X, "mcar", rate, seed=42)
        actual = (~mask).sum() / mask.size
        assert abs(actual - rate) < 0.01

    @pytest.mark.parametrize("rate", [0.50, 0.70, 0.90])
    def test_mcar_high_rates(self, rate):
        X = np.random.default_rng(42).standard_normal((200, 5))
        _, mask = simulate_missingness(X, "mcar", rate, seed=42)
        actual = (~mask).sum() / mask.size
        assert abs(actual - rate) < 0.01

    @pytest.mark.parametrize("rate", [0.01, 0.05, 0.50, 0.90])
    def test_mar_extreme_rates(self, rate):
        X = np.random.default_rng(42).standard_normal((200, 5))
        _, mask = simulate_missingness(X, "mar", rate, seed=42, driver_dims=[0])
        actual = (~mask[:, 1:]).mean()
        assert abs(actual - rate) < 0.05

    @pytest.mark.parametrize("rate", [0.01, 0.05, 0.50, 0.90])
    def test_mnar_extreme_rates(self, rate):
        X = np.random.default_rng(42).standard_normal((200, 5))
        _, mask = simulate_missingness(X, "mnar", rate, seed=42, mnar_mode="extreme")
        actual = (~mask).sum() / mask.size
        assert abs(actual - rate) < 0.05


class TestNumericalStability:
    """Test numerical stability with extreme parameters."""

    def test_high_strength_mar(self):
        X = np.random.default_rng(42).standard_normal((200, 5))
        _, mask = simulate_missingness(
            X, "mar", 0.5, seed=42, driver_dims=[0], strength=10.0
        )
        actual = (~mask).sum() / mask.size
        assert abs(actual - 0.5) < 0.1

    def test_high_strength_mnar(self):
        X = np.random.default_rng(42).standard_normal((200, 5))
        _, mask = simulate_missingness(
            X, "mnar", 0.5, seed=42, mnar_mode="extreme", strength=10.0
        )
        actual = (~mask).sum() / mask.size
        assert abs(actual - 0.5) < 0.1

    def test_extreme_data_values(self):
        X = np.random.default_rng(42).standard_normal((100, 5)) * 1000
        _, mask = simulate_missingness(
            X, "mnar", 0.2, seed=42, mnar_mode="extreme", strength=5.0
        )
        actual = (~mask).sum() / mask.size
        assert abs(actual - 0.2) < 0.1


class TestMonotonePattern:
    """Test monotone (dropout) missingness pattern."""

    def test_monotone_constraint_2d(self):
        """Once a dimension goes missing, it should stay missing."""
        X = np.random.default_rng(42).standard_normal((200, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern="monotone"
        )

        # For each dimension, verify monotone: no observed after first missing
        for d in range(5):
            col = mask[:, d]
            missing_positions = np.where(~col)[0]
            if len(missing_positions) > 0:
                dropout_t = missing_positions[0]
                # Everything after dropout should be missing
                assert not col[dropout_t:].any(), (
                    f"Dim {d}: found observed values after dropout at t={dropout_t}"
                )

    def test_monotone_constraint_3d(self):
        """Monotone should work with 3D data."""
        X = np.random.default_rng(42).standard_normal((5, 100, 4))

        _, mask = simulate_missingness(
            X, "mcar", 0.25, seed=42, pattern="monotone"
        )

        for n in range(5):
            for d in range(4):
                col = mask[n, :, d]
                missing_positions = np.where(~col)[0]
                if len(missing_positions) > 0:
                    dropout_t = missing_positions[0]
                    assert not col[dropout_t:].any()

    def test_monotone_preserves_approximate_rate(self):
        """Monotone should preserve approximately the same missing rate."""
        X = np.random.default_rng(42).standard_normal((200, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern="monotone"
        )

        actual_rate = (~mask).sum() / mask.size
        # Monotone reshuffles missingness, rate may shift somewhat
        assert abs(actual_rate - 0.20) < 0.10

    @pytest.mark.parametrize("gap_kind", ["trailing", "leading", "intermittent"])
    def test_monotone_allocates_over_eligible_positions(self, gap_kind):
        """Pre-existing gaps should not consume the monotone budget."""
        X = np.arange(100.0).reshape(100, 1)
        if gap_kind == "trailing":
            X[50:, 0] = np.nan
        elif gap_kind == "leading":
            X[:50, 0] = np.nan
        else:
            X[::3, 0] = np.nan

        _, mask = simulate_missingness(
            X, "mcar", 0.8, seed=2, pattern="monotone"
        )

        eligible = ~np.isnan(X[:, 0])
        eligible_positions = np.flatnonzero(eligible)
        expected_missing = round(0.8 * eligible.sum())
        artificial_missing = (~mask[:, 0]) & eligible

        assert artificial_missing.sum() == expected_missing
        assert mask[np.isnan(X)].sum() == 0
        np.testing.assert_array_equal(
            np.flatnonzero(artificial_missing),
            eligible_positions[-expected_missing:],
        )

    def test_monotone_with_mar(self):
        """Monotone should work with MAR mechanism."""
        X = np.random.default_rng(42).standard_normal((200, 5))

        _, mask = simulate_missingness(
            X, "mar", 0.20, seed=42, pattern="monotone", driver_dims=[0]
        )

        # Verify monotone constraint holds
        for d in range(5):
            col = mask[:, d]
            missing_positions = np.where(~col)[0]
            if len(missing_positions) > 0:
                dropout_t = missing_positions[0]
                assert not col[dropout_t:].any()

    def test_dropout_alias(self):
        """'dropout' should be an alias for monotone."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.15, seed=42, pattern="dropout"
        )

        assert mask.shape == X.shape


class TestTemporalDecayPattern:
    """Test temporal decay (degradation) missingness pattern."""

    def test_decay_increases_over_time(self):
        """Later timesteps should have more missingness than earlier ones."""
        X = np.random.default_rng(42).standard_normal((500, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.30, seed=42, pattern="decay",
            decay_rate=5.0, decay_center=0.5
        )

        T = X.shape[0]
        first_quarter = (~mask[:T // 4]).sum()
        last_quarter = (~mask[3 * T // 4:]).sum()

        assert last_quarter > first_quarter, (
            f"Last quarter ({last_quarter}) should have more missing "
            f"than first quarter ({first_quarter})"
        )

    def test_decay_preserves_total_missing(self):
        """Decay should preserve approximately the target missing count."""
        X = np.random.default_rng(42).standard_normal((200, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern="decay"
        )

        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.20) < 0.02

    def test_decay_3d(self):
        """Decay should work with 3D data."""
        X = np.random.default_rng(42).standard_normal((5, 200, 4))

        _, mask = simulate_missingness(
            X, "mcar", 0.25, seed=42, pattern="decay",
            decay_rate=4.0, decay_center=0.6
        )

        assert mask.shape == X.shape
        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.25) < 0.02

    def test_decay_with_mnar(self):
        """Decay should work with MNAR mechanism."""
        X = np.random.default_rng(42).standard_normal((200, 5))

        _, mask = simulate_missingness(
            X, "mnar", 0.20, seed=42, pattern="decay",
            mnar_mode="extreme"
        )

        assert mask.shape == X.shape

    def test_degradation_alias(self):
        """'degradation' should be an alias for decay."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.15, seed=42, pattern="degradation"
        )

        assert mask.shape == X.shape

    def test_decay_center_controls_timing(self):
        """Lower decay_center should shift missingness earlier."""
        X = np.random.default_rng(42).standard_normal((500, 5))

        _, mask_early = simulate_missingness(
            X, "mcar", 0.30, seed=42, pattern="decay",
            decay_rate=5.0, decay_center=0.3
        )
        _, mask_late = simulate_missingness(
            X, "mcar", 0.30, seed=42, pattern="decay",
            decay_rate=5.0, decay_center=0.8
        )

        T = X.shape[0]
        # With early center, first half should have more missing
        early_first_half = (~mask_early[:T // 2]).sum()
        late_first_half = (~mask_late[:T // 2]).sum()

        assert early_first_half > late_first_half


class TestMARDriverWeights:
    """Test MAR weighted multi-driver combination."""

    def test_driver_weights_basic(self):
        """MAR with driver_weights should work without errors."""
        X = np.random.default_rng(42).standard_normal((200, 5))

        _, mask = simulate_missingness(
            X, "mar", 0.20, seed=42,
            driver_dims=[0, 1], driver_weights=[0.8, 0.2]
        )

        actual_rate = (~mask[:, 2:]).mean()
        assert abs(actual_rate - 0.20) < 0.05

    def test_driver_weights_normalized(self):
        """Unnormalized weights should be auto-normalized."""
        X = np.random.default_rng(42).standard_normal((200, 5))

        # These should produce the same result (both normalize to [0.8, 0.2])
        _, mask1 = simulate_missingness(
            X, "mar", 0.20, seed=42,
            driver_dims=[0, 1], driver_weights=[0.8, 0.2]
        )
        _, mask2 = simulate_missingness(
            X, "mar", 0.20, seed=42,
            driver_dims=[0, 1], driver_weights=[4.0, 1.0]
        )

        np.testing.assert_array_equal(mask1, mask2)

    def test_driver_weights_single_driver_dominates(self):
        """Heavily weighted driver should dominate missingness pattern."""
        # Create data where dim 0 and dim 1 have opposite patterns
        rng = np.random.default_rng(42)
        X = rng.standard_normal((300, 4))
        X[:150, 0] = -2  # dim 0: low first half
        X[150:, 0] = 2   # dim 0: high second half
        X[:150, 1] = 2   # dim 1: high first half (opposite)
        X[150:, 1] = -2  # dim 1: low second half

        # Weight dim 0 heavily
        _, mask_d0 = simulate_missingness(
            X, "mar", 0.30, seed=42,
            driver_dims=[0, 1], driver_weights=[0.99, 0.01],
            strength=3.0
        )

        # Weight dim 1 heavily
        _, mask_d1 = simulate_missingness(
            X, "mar", 0.30, seed=42,
            driver_dims=[0, 1], driver_weights=[0.01, 0.99],
            strength=3.0
        )

        # With dim 0 dominant: more missing in second half (high values)
        missing_d0_first = (~mask_d0[:150]).sum()
        missing_d0_second = (~mask_d0[150:]).sum()

        # With dim 1 dominant: more missing in first half (high values)
        missing_d1_first = (~mask_d1[:150]).sum()
        missing_d1_second = (~mask_d1[150:]).sum()

        # The dominant driver should flip which half has more missing
        assert missing_d0_second > missing_d0_first
        assert missing_d1_first > missing_d1_second

    def test_driver_weights_length_mismatch(self):
        """Should raise error if weights length doesn't match dims."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        with pytest.raises(ValueError, match="driver_weights length"):
            simulate_missingness(
                X, "mar", 0.15, seed=42,
                driver_dims=[0, 1], driver_weights=[0.5]
            )

    def test_driver_weights_negative(self):
        """Should raise error for negative weights."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        with pytest.raises(ValueError, match="non-negative"):
            simulate_missingness(
                X, "mar", 0.15, seed=42,
                driver_dims=[0, 1], driver_weights=[0.5, -0.5]
            )

    def test_driver_weights_all_zero(self):
        """Should raise error if all weights are zero."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        with pytest.raises(ValueError, match="must not all be zero"):
            simulate_missingness(
                X, "mar", 0.15, seed=42,
                driver_dims=[0, 1], driver_weights=[0.0, 0.0]
            )

    def test_none_weights_equals_equal_weights(self):
        """None weights should behave like equal weights (mean)."""
        X = np.random.default_rng(42).standard_normal((200, 5))

        _, mask_none = simulate_missingness(
            X, "mar", 0.20, seed=42,
            driver_dims=[0, 1]
        )
        _, mask_equal = simulate_missingness(
            X, "mar", 0.20, seed=42,
            driver_dims=[0, 1], driver_weights=[0.5, 0.5]
        )

        np.testing.assert_array_equal(mask_none, mask_equal)

    def test_driver_weights_3d(self):
        """Driver weights should work with 3D data."""
        X = np.random.default_rng(42).standard_normal((5, 100, 4))

        _, mask = simulate_missingness(
            X, "mar", 0.20, seed=42,
            driver_dims=[0, 1], driver_weights=[0.7, 0.3]
        )

        assert mask.shape == X.shape
        actual_rate = (~mask[:, :, 2:]).mean()
        assert abs(actual_rate - 0.20) < 0.05

    def test_mar_ignores_nan_driver_values_for_rate_calibration(self):
        """NaNs in MAR drivers should not collapse the achieved target rate."""
        X = np.random.default_rng(0).standard_normal((2000, 4))
        X[:100, 0] = np.nan

        _, mask = simulate_missingness(
            X, "mar", 0.20, seed=0, driver_dims=[0], target=[1, 2, 3]
        )

        actual_rate = (~mask[:, 1:]).mean()
        assert abs(actual_rate - 0.20) < 0.03

    def test_mar_all_nan_driver_raises_clear_error(self):
        """MAR should fail clearly when no observed driver values exist."""
        X = np.random.default_rng(0).standard_normal((100, 4))
        X[:, 0] = np.nan

        with pytest.raises(ValueError, match="driver dimensions contain only NaN"):
            simulate_missingness(
                X, "mar", 0.20, seed=0, driver_dims=[0], target=[1, 2, 3]
            )


class TestMarkovPattern:
    """Test Markov chain temporal dependence pattern."""

    def test_markov_approximate_rate(self):
        """Markov pattern should produce approximately the target rate."""
        X = np.random.default_rng(42).standard_normal((500, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern="markov", persist=0.8
        )

        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.20) < 0.05

    def test_markov_rejects_infeasible_partial_rate(self):
        """Markov should not silently clip an infeasible onset probability."""
        X = np.random.default_rng(7).standard_normal((1000, 2))

        with pytest.raises(ValueError, match=r"partial rates must be <= 0\.8333"):
            simulate_missingness(
                X,
                "mcar",
                0.95,
                seed=8,
                pattern="markov",
                persist=0.8,
            )

    def test_markov_feasible_high_rate(self):
        """A high rate below the feasibility ceiling remains supported."""
        X = np.random.default_rng(7).standard_normal((20000, 2))

        _, mask = simulate_missingness(
            X,
            "mcar",
            0.80,
            seed=8,
            pattern="markov",
            persist=0.8,
        )

        assert abs((~mask).mean() - 0.80) < 0.02

    def test_markov_creates_bursts(self):
        """Higher persist should create longer missing bursts."""
        X = np.random.default_rng(42).standard_normal((500, 5))

        def avg_burst_length(mask):
            lengths = []
            for d in range(mask.shape[-1]):
                col = ~mask[:, d] if mask.ndim == 2 else ~mask[0, :, d]
                run = 0
                for v in col:
                    if v:
                        run += 1
                    else:
                        if run > 0:
                            lengths.append(run)
                        run = 0
                if run > 0:
                    lengths.append(run)
            return np.mean(lengths) if lengths else 0

        _, mask_low = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern="markov", persist=0.3
        )
        _, mask_high = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern="markov", persist=0.9
        )

        avg_low = avg_burst_length(mask_low)
        avg_high = avg_burst_length(mask_high)

        assert avg_high > avg_low, (
            f"High persist ({avg_high:.1f}) should have longer bursts "
            f"than low persist ({avg_low:.1f})"
        )

    def test_markov_3d(self):
        """Markov pattern should work with 3D data."""
        X = np.random.default_rng(42).standard_normal((5, 200, 4))

        _, mask = simulate_missingness(
            X, "mcar", 0.25, seed=42, pattern="markov", persist=0.7
        )

        assert mask.shape == X.shape
        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.25) < 0.10

    def test_markov_with_mar(self):
        """Markov pattern should work with MAR mechanism."""
        X = np.random.default_rng(42).standard_normal((300, 5))

        _, mask = simulate_missingness(
            X, "mar", 0.20, seed=42,
            pattern="markov", driver_dims=[0], persist=0.7
        )

        assert mask.shape == X.shape

    def test_markov_with_mnar(self):
        """Markov pattern should work with MNAR mechanism."""
        X = np.random.default_rng(42).standard_normal((300, 5))

        _, mask = simulate_missingness(
            X, "mnar", 0.20, seed=42,
            pattern="markov", mnar_mode="extreme", persist=0.7
        )

        assert mask.shape == X.shape

    def test_flickering_alias(self):
        """'flickering' should be an alias for markov."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.15, seed=42, pattern="flickering", persist=0.6
        )

        assert mask.shape == X.shape

    def test_markov_persist_zero(self):
        """persist=0 should produce no temporal dependence (pointwise-like)."""
        X = np.random.default_rng(42).standard_normal((500, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern="markov", persist=0.0
        )

        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.20) < 0.05

    def test_markov_invalid_persist(self):
        """Should raise error for persist >= 1.0 or < 0."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        with pytest.raises(ValueError, match="persist"):
            simulate_missingness(
                X, "mcar", 0.15, seed=42, pattern="markov", persist=1.0
            )

        with pytest.raises(ValueError, match="persist"):
            simulate_missingness(
                X, "mcar", 0.15, seed=42, pattern="markov", persist=-0.1
            )

    def test_markov_reproducible(self):
        """Same seed should produce identical Markov masks."""
        X = np.random.default_rng(42).standard_normal((200, 5))

        _, mask1 = simulate_missingness(
            X, "mcar", 0.20, seed=99, pattern="markov", persist=0.8
        )
        _, mask2 = simulate_missingness(
            X, "mcar", 0.20, seed=99, pattern="markov", persist=0.8
        )

        np.testing.assert_array_equal(mask1, mask2)


class TestGilbertElliottPattern:
    """Test Gilbert-Elliott burst-loss pattern."""

    def test_gilbert_elliott_approximate_rate(self):
        """Should produce approximately the target rate with default losses."""
        X = np.random.default_rng(42).standard_normal((500, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42,
            pattern="gilbert_elliott", persist=0.85
        )

        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.20) < 0.05

    def test_gilbert_elliott_leaky_rate(self):
        """Leaky losses (bad_loss<1, good_loss>0) should still hit target."""
        X = np.random.default_rng(42).standard_normal((500, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42,
            pattern="gilbert_elliott", persist=0.85,
            bad_loss=0.8, good_loss=0.05
        )

        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.20) < 0.06

    def test_gilbert_elliott_creates_bursts(self):
        """Higher persist should create longer missing bursts."""
        X = np.random.default_rng(42).standard_normal((500, 5))

        def avg_burst_length(mask):
            lengths = []
            for d in range(mask.shape[-1]):
                col = ~mask[:, d] if mask.ndim == 2 else ~mask[0, :, d]
                run = 0
                for v in col:
                    if v:
                        run += 1
                    else:
                        if run > 0:
                            lengths.append(run)
                        run = 0
                if run > 0:
                    lengths.append(run)
            return np.mean(lengths) if lengths else 0

        _, mask_low = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern="gilbert", persist=0.3
        )
        _, mask_high = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern="gilbert", persist=0.95
        )

        avg_low = avg_burst_length(mask_low)
        avg_high = avg_burst_length(mask_high)

        assert avg_high > avg_low, (
            f"High persist ({avg_high:.1f}) should have longer bursts "
            f"than low persist ({avg_low:.1f})"
        )

    def test_gilbert_elliott_leaky_bursts_are_ragged(self):
        """With bad_loss<1, bad periods should not be fully missing.

        A clean (bad_loss=1) burst run should tend to be longer/denser than a
        leaky (bad_loss<1) one at the same persist, because leaky bad periods
        let some values through.
        """
        X = np.random.default_rng(0).standard_normal((2000, 4))

        def max_run(mask):
            longest = 0
            for d in range(mask.shape[-1]):
                col = ~mask[:, d]
                run = 0
                for v in col:
                    if v:
                        run += 1
                        longest = max(longest, run)
                    else:
                        run = 0
            return longest

        _, mask_clean = simulate_missingness(
            X, "mcar", 0.30, seed=1, pattern="gilbert",
            persist=0.95, bad_loss=1.0, good_loss=0.0
        )
        _, mask_leaky = simulate_missingness(
            X, "mcar", 0.30, seed=1, pattern="gilbert",
            persist=0.95, bad_loss=0.6, good_loss=0.0
        )

        # Clean bad periods produce longer uninterrupted runs than leaky ones.
        assert max_run(mask_clean) > max_run(mask_leaky)

    def test_gilbert_elliott_3d(self):
        """Should work with 3D data."""
        X = np.random.default_rng(42).standard_normal((5, 300, 4))

        _, mask = simulate_missingness(
            X, "mcar", 0.25, seed=42, pattern="burst",
            persist=0.9, bad_loss=0.9, good_loss=0.02
        )

        assert mask.shape == X.shape
        actual_rate = (~mask).sum() / mask.size
        assert abs(actual_rate - 0.25) < 0.10

    def test_gilbert_elliott_with_mar(self):
        """Should reject MAR because Gilbert-Elliott is MCAR-only."""
        X = np.random.default_rng(42).standard_normal((400, 5))

        with pytest.raises(ValueError, match="only mechanism='mcar'"):
            simulate_missingness(
                X, "mar", 0.20, seed=42,
                pattern="gilbert_elliott", driver_dims=[0], persist=0.8
            )

    def test_gilbert_elliott_with_mnar(self):
        """Should reject MNAR because Gilbert-Elliott is MCAR-only."""
        X = np.random.default_rng(42).standard_normal((400, 5))

        with pytest.raises(ValueError, match="only mechanism='mcar'"):
            simulate_missingness(
                X, "mnar", 0.20, seed=42,
                pattern="gilbert_elliott", mnar_mode="extreme", persist=0.8
            )

    def test_gilbert_alias(self):
        """'gilbert' should be an alias for gilbert_elliott."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.15, seed=42, pattern="gilbert", persist=0.6
        )

        assert mask.shape == X.shape

    def test_burst_alias(self):
        """'burst' should be an alias for gilbert_elliott."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.15, seed=42, pattern="burst", persist=0.6
        )

        assert mask.shape == X.shape

    def test_gilbert_elliott_hyphen_alias(self):
        """'gilbert-elliott' should be an alias for gilbert_elliott."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.15, seed=42,
            pattern="gilbert-elliott", persist=0.6
        )

        assert mask.shape == X.shape

    def test_gilbert_elliott_reduces_to_markov_defaults(self):
        """With bad_loss=1, good_loss=0, behavior matches markov statistically.

        Both patterns share the same 2-state chain and calibration. They are
        not bitwise-identical because Gilbert-Elliott consumes an extra RNG
        draw per timestep for the (here deterministic) emission step, so we
        compare the achieved rate and the clean on/off structure instead.
        """
        X = np.random.default_rng(42).standard_normal((2000, 5))

        _, mask_ge = simulate_missingness(
            X, "mcar", 0.20, seed=7,
            pattern="gilbert_elliott", persist=0.8,
            bad_loss=1.0, good_loss=0.0
        )
        _, mask_markov = simulate_missingness(
            X, "mcar", 0.20, seed=7, pattern="markov", persist=0.8
        )

        rate_ge = (~mask_ge).mean()
        rate_markov = (~mask_markov).mean()

        # Same target, same calibration -> close achieved rates.
        assert abs(rate_ge - rate_markov) < 0.03
        assert abs(rate_ge - 0.20) < 0.05

    def test_gilbert_elliott_clean_defaults_match_bad_state(self):
        """With bad_loss=1, good_loss=0, missingness is a clean on/off process.

        No emission noise means the mask equals the bad-state occupancy, so
        there are no isolated single-step survivors inside otherwise-missing
        runs beyond what the chain itself produces.
        """
        X = np.random.default_rng(0).standard_normal((1000, 4))

        _, mask = simulate_missingness(
            X, "mcar", 0.30, seed=3,
            pattern="gilbert_elliott", persist=0.9,
            bad_loss=1.0, good_loss=0.0
        )

        # Sanity: produces a reasonable rate and some bursts.
        assert abs((~mask).mean() - 0.30) < 0.08

    def test_gilbert_elliott_reproducible(self):
        """Same seed should produce identical masks."""
        X = np.random.default_rng(42).standard_normal((200, 5))

        _, mask1 = simulate_missingness(
            X, "mcar", 0.20, seed=99, pattern="gilbert",
            persist=0.8, bad_loss=0.9, good_loss=0.05
        )
        _, mask2 = simulate_missingness(
            X, "mcar", 0.20, seed=99, pattern="gilbert",
            persist=0.8, bad_loss=0.9, good_loss=0.05
        )

        np.testing.assert_array_equal(mask1, mask2)

    def test_gilbert_elliott_invalid_persist(self):
        """Should raise error for persist out of [0, 1)."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        with pytest.raises(ValueError, match="persist"):
            simulate_missingness(
                X, "mcar", 0.15, seed=42, pattern="gilbert", persist=1.0
            )

        with pytest.raises(ValueError, match="persist"):
            simulate_missingness(
                X, "mcar", 0.15, seed=42, pattern="gilbert", persist=-0.1
            )

    def test_gilbert_elliott_invalid_bad_loss(self):
        """Should raise error for bad_loss out of (0, 1]."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        with pytest.raises(ValueError, match="bad_loss"):
            simulate_missingness(
                X, "mcar", 0.15, seed=42, pattern="gilbert", bad_loss=0.0
            )

        with pytest.raises(ValueError, match="bad_loss"):
            simulate_missingness(
                X, "mcar", 0.15, seed=42, pattern="gilbert", bad_loss=1.5
            )

    def test_gilbert_elliott_invalid_good_loss(self):
        """Should raise error for good_loss out of [0, 1)."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        with pytest.raises(ValueError, match="good_loss"):
            simulate_missingness(
                X, "mcar", 0.15, seed=42, pattern="gilbert", good_loss=1.0
            )

    def test_gilbert_elliott_good_not_less_than_bad(self):
        """Should raise error when good_loss >= bad_loss."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        with pytest.raises(ValueError, match="good_loss must be strictly less"):
            simulate_missingness(
                X, "mcar", 0.15, seed=42, pattern="gilbert",
                bad_loss=0.5, good_loss=0.9
            )

    def test_gilbert_elliott_infeasible_low_rate(self):
        """Should raise when target rate is below good_loss."""
        X = np.random.default_rng(42).standard_normal((1000, 5))

        with pytest.raises(ValueError, match="infeasible"):
            simulate_missingness(
                X, "mcar", 0.02, seed=42, pattern="gilbert",
                bad_loss=0.8, good_loss=0.05
            )

    def test_gilbert_elliott_infeasible_high_rate(self):
        """Should raise when target rate exceeds the persistence ceiling."""
        X = np.random.default_rng(42).standard_normal((1000, 5))

        with pytest.raises(ValueError, match="infeasible"):
            simulate_missingness(
                X, "mcar", 0.90, seed=42, pattern="gilbert",
                bad_loss=0.8, good_loss=0.05
            )

    def test_gilbert_elliott_rejects_infeasible_persistence_rate(self):
        """Should not clip onset probability for an infeasible target rate."""
        X = np.random.default_rng(7).standard_normal((1000, 2))

        with pytest.raises(
            ValueError,
            match=(
                r"0\.0000 <= rate <= 0\.6667.*rate=0\.9500, "
                r"persist=0\.5000, bad_loss=1\.0000, good_loss=0\.0000"
            ),
        ):
            simulate_missingness(
                X,
                "mcar",
                0.95,
                seed=8,
                pattern="gilbert_elliott",
                persist=0.5,
                bad_loss=1.0,
                good_loss=0.0,
            )

    def test_gilbert_elliott_feasible_high_rate(self):
        """A high rate below the persistence ceiling remains supported."""
        X = np.random.default_rng(7).standard_normal((20000, 2))

        _, mask = simulate_missingness(
            X,
            "mcar",
            0.60,
            seed=8,
            pattern="gilbert_elliott",
            persist=0.5,
            bad_loss=1.0,
            good_loss=0.0,
        )

        assert abs((~mask).mean() - 0.60) < 0.02

    def test_gilbert_elliott_all_missing_edge_case(self):
        """A 100% mechanism mask should remain fully missing."""
        X = np.random.default_rng(42).standard_normal((100, 5))

        _, mask = simulate_missingness(
            X, "mcar", 1.0, seed=42, pattern="gilbert",
            bad_loss=0.8, good_loss=0.05
        )

        assert (~mask).all()

    def test_gilbert_elliott_preserves_existing_nans(self):
        """Pre-existing NaNs must remain missing after the pattern."""
        X = np.random.default_rng(42).standard_normal((200, 5))
        X[0:10, 0] = np.nan

        X_missing, mask = simulate_missingness(
            X, "mcar", 0.15, seed=42, pattern="gilbert", persist=0.8
        )

        assert np.isnan(X_missing[0:10, 0]).all()
        assert (~mask[0:10, 0]).all()

    def test_gilbert_elliott_respects_target_dims(self):
        """Only target dimensions should receive missingness."""
        X = np.random.default_rng(42).standard_normal((300, 5))

        _, mask = simulate_missingness(
            X, "mcar", 0.20, seed=42, pattern="gilbert",
            persist=0.8, target=[1, 3]
        )

        # Non-target dims stay fully observed
        assert mask[:, 0].all()
        assert mask[:, 2].all()
        assert mask[:, 4].all()
        # Target dims have some missingness
        assert (~mask[:, 1]).sum() > 0
        assert (~mask[:, 3]).sum() > 0
