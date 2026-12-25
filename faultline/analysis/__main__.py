"""Run every analysis in dependency order on the records under FAULTLINE_RESULTS.

    python -m faultline.analysis

The last three steps read circuits from Google's Willow archive and are skipped without it.
"""
import subprocess
import sys

from faultline.io import willow_archive

STEPS = ("analysis.site_cost", "analysis.site_cost_details", "analysis.detector_priors",
         "analysis.decoder_faults", "analysis.protection", "certificates",
         "analysis.cross_code", "analysis.growth_reference", "analysis.rate_limits",
         "analysis.budgets", "analysis.boundary_geometry", "analysis.readout_line",
         "analysis.fault_budget", "analysis.stopped_runs", "analysis.resent_frames")
WILLOW = ("signatures", "encoding", "analysis.encoding_bound")

if __name__ == "__main__":
    steps = STEPS
    if willow_archive().exists():
        steps += WILLOW
    else:
        print("no Willow archive at", willow_archive(), "- skipping", ", ".join(WILLOW))
    for step in steps:
        print("==", step, flush=True)
        subprocess.run([sys.executable, "-m", "faultline."+step], check=True)
