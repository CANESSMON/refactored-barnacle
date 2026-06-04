"""
MeSH Prediction Pipeline — Orchestrator
=========================================
Run the entire pipeline end-to-end, or individual phases.

Usage:
    python run_pipeline.py --all              # Run phases 1-5 (data prep + baseline)
    python run_pipeline.py --phase 1          # Run a single phase
    python run_pipeline.py --train            # Run transformer training
    python run_pipeline.py --evaluate         # Run evaluation
    python run_pipeline.py --top-k 500        # Override label count
"""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="MeSH Prediction Pipeline")
    parser.add_argument("--all", action="store_true", help="Run phases 1-5 (data prep + baseline)")
    parser.add_argument("--phase", type=int, choices=[1,2,3,4,5], help="Run specific phase")
    parser.add_argument("--train", action="store_true", help="Run transformer training (Phase 6)")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation (Phase 10)")
    parser.add_argument("--threshold", action="store_true", help="Optimise threshold (Phase 11)")
    parser.add_argument("--top-k", type=int, default=None, help="Number of top labels")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    if args.all or args.phase == 1:
        print("\n" + "="*60)
        print("  PHASE 1: Data Analysis")
        print("="*60)
        import data_analysis
        data_analysis.run()

    if args.all or args.phase == 2:
        print("\n" + "="*60)
        print("  PHASE 2: Build Label Vocabulary")
        print("="*60)
        import build_vocabulary
        build_vocabulary.run(top_k=args.top_k)

    if args.all or args.phase == 3:
        print("\n" + "="*60)
        print("  PHASE 3: Build Data Splits")
        print("="*60)
        import build_splits
        build_splits.run()

    if args.all or args.phase == 5:
        print("\n" + "="*60)
        print("  PHASE 5: Baseline Model")
        print("="*60)
        import baseline
        baseline.run()

    if args.train:
        print("\n" + "="*60)
        print("  PHASE 6: Transformer Training")
        print("="*60)
        import train
        train.run(top_k=args.top_k, num_epochs=args.epochs, batch_size=args.batch_size)

    if args.threshold:
        print("\n" + "="*60)
        print("  PHASE 11: Threshold Optimisation")
        print("="*60)
        import optimize_threshold
        optimize_threshold.run()

    if args.evaluate:
        print("\n" + "="*60)
        print("  PHASE 10: Evaluation")
        print("="*60)
        import evaluate
        evaluate.evaluate_model()

    if not any([args.all, args.phase, args.train, args.evaluate, args.threshold]):
        parser.print_help()


if __name__ == "__main__":
    main()
