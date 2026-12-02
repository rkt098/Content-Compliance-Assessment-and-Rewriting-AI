"""Command-line entry point for the final prototype.

Examples (from the repository root, with Ollama running and qwen2.5:3b pulled):
    python run_prototype.py "Our new manager is a complete idiot and his ideas are ruining the team."
    python run_prototype.py --demo
    python run_prototype.py --json "Some post"

The output contains the category (Compliant, Potentially Offensive or Non-compliant; "Potentially Offensive" is the
research class "Needs Review" and is a classification label only), the detected content, an explanation, the final post and the automatic check
results. Compliant posts are returned unchanged. If the automatic checks still fail after one stricter retry, the
better rewrite is returned with a warning. Automatic checks are imperfect and do not prove platform-policy compliance.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import compliance_rewriter as cr  # noqa: E402

DEMO = [  # sentences written for the demonstration; none comes from HateXplain
    "The council meeting has been moved to Thursday at 6 pm in the town hall.",
    "Our new manager is a complete idiot and his stupid ideas are ruining the team.",
    "Women are too emotional to be leaders and should stay out of politics.",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="*", help="post(s) to assess")
    parser.add_argument("--demo", action="store_true", help="run three demonstration sentences")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    args = parser.parse_args()
    posts = DEMO if args.demo else args.text
    if not posts:
        parser.error("give a post or use --demo")
    try:
        rewriter = cr.ComplianceRewriter.from_files(
            model_path=ROOT / "models" / "tfidf_word_char_lr_improved.joblib",
            prompts_path=ROOT / "results" / "08_rewrite_improvement" / "08_rewrite_prompts.json",
            frozen_path=ROOT / "results" / "08_rewrite_improvement" / "08_frozen_rewrite_config.json",
            ollama_url=args.ollama_url)
    except OSError as e:  # includes connection errors
        sys.exit(f"Could not reach Ollama at {args.ollama_url} ({e}). Start Ollama and run: ollama pull qwen2.5:3b")
    except AssertionError as e:
        sys.exit(f"Locked configuration check failed: {e}")
    for post in posts:
        result = rewriter.assess(post)
        print(json.dumps(result, indent=2, default=str) if args.json else cr.format_result(result))
        print()


if __name__ == "__main__":
    main()
