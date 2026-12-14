"""e850/analyze_results.py statistics (python tests/test_e850_analyze.py, or pytest)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("ar", Path(__file__).resolve().parents[1] / "e850" / "analyze_results.py")
ar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ar)


def test_stats():
    s = ar.stats([float(v) for v in range(1, 11)])  # 1..10
    assert s["mean"] == 5.5 and s["median"] == 5.5 and s["n"] == 10
    assert abs(s["std"] - 3.0277) < 1e-3          # sample standard deviation
    assert s["p95"] == 10.0                        # nearest rank: index round(0.95 * 9) = 9
    s30 = ar.stats([float(v) for v in range(30)])
    assert s30["p95"] == 28.0                      # index round(0.95 * 29) = 28
    assert ar.stats([2.0])["std"] == 0.0


def test_busy_freq():
    rows = [{"util_cpu0": "100", "util_cpu4": "0", "freq_policy0_mhz": "2002", "freq_policy4_mhz": "546"},
            {"util_cpu0": "50", "util_cpu4": "50", "freq_policy0_mhz": "1000", "freq_policy4_mhz": "2000"}]
    f = ar.busy_freq(rows, ["util_cpu0", "util_cpu4"], ["freq_policy0_mhz", "freq_policy4_mhz"])
    assert abs(f - (100 * 2002 + 50 * 1000 + 50 * 2000) / 200) < 1e-9   # idle cluster at 546 has no weight


if __name__ == "__main__":
    test_stats()
    test_busy_freq()
    print("ok")
