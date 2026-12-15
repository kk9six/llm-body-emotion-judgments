"""Run the statistical analyses or draw the figures."""

import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["counts", "ratings", "individual", "all", "figures", "public"],
        nargs="?",
        default="counts",
        help="Run one analysis (default: counts, also called public), all analyses, or figures",
    )
    args = parser.parse_args()
    stage = "counts" if args.stage == "public" else args.stage
    for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
        os.environ[key] = "1"
    from analysis.paper import OUTPUT, source

    if stage in ("ratings", "individual", "all"):
        from analysis.paper.ratings import missing_inputs

        if missing_inputs(individual=stage != "ratings"):
            parser.error(
                "Download participant-data.zip from https://osf.io/bf75k/ and extract it in the repository root "
                "(see docs/access.md). The counts and figures stages work without it."
            )

    if stage == "figures":
        from analysis.plots import figures

        figures.run()
        print("Wrote 14 PDFs to output/figures/.")
        return
    if stage in ("counts", "all"):
        from analysis.paper import alignment, divergence, recognition, sensitivity, vote

        alignment.run(OUTPUT)
        sensitivity.run(OUTPUT)
        recognition.run()
        vote.main()
        divergence.run()
        source.counts()
    if stage in ("ratings", "all"):
        from analysis.paper import compare, panels, ratings, sensitivity

        # The full run fits this model once in presentation order in human.run().
        ratings.run(OUTPUT, fit_factorial=stage == "ratings")
        sensitivity.run_ratings(OUTPUT)
        compare.run()
        panels.calculate()
    if stage in ("individual", "all"):
        from analysis.paper import behavior, human, personality, ratings, release

        human.run(OUTPUT)
        behavior.run()
        personality.run(OUTPUT)
        source.individual()
        data = release()
        ratings.response_time_summary(data.label_trials, data.grid_trials).to_csv(
            OUTPUT / "response_times.csv", index=False, float_format="%.2f"
        )
    if stage in ("ratings", "all"):
        source.ratings()
    if stage == "all":
        from analysis.materials import cue_counts, read_items

        print("Temporal cue counts", cue_counts(read_items("descriptions/motion.csv").values()))
    print(f"Saved results for {stage} in output/.")


if __name__ == "__main__":
    main()
