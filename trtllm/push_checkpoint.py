"""Upload a merged InternVL HF checkpoint directory as a W&B 'model' artifact.

Run on Blackwell (or any machine with the merged checkpoint) AFTER merge_lora.py:

    python push_checkpoint.py \\
        --ckpt ../models/internvl3-2b-invoice-merged \\
        --project invoice_vlm \\
        --entity jjy8301004-sungkyunkwan-university \\
        --name internvl3-2b-invoice \\
        --alias best

The Jetson then fetches it with fetch_and_build.sh:
    ARTIFACT=jjy8301004-sungkyunkwan-university/invoice_vlm/internvl3-2b-invoice:best
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True,
                    help="merged InternVL HF checkpoint dir (output of merge_lora.py)")
    ap.add_argument("--project", required=True, help="W&B project name")
    ap.add_argument("--entity", default=None, help="W&B entity/username")
    ap.add_argument("--name", required=True,
                    help="artifact name, e.g. internvl3-2b-invoice")
    ap.add_argument("--alias", default="latest",
                    help="artifact alias to attach (default: latest)")
    ap.add_argument("--description", default=None)
    args = ap.parse_args()

    import wandb

    ckpt = os.path.abspath(args.ckpt)
    if not os.path.isdir(ckpt):
        raise SystemExit(f"checkpoint dir not found: {ckpt}")

    # Pull training metadata to surface as artifact metadata
    meta_path = os.path.join(ckpt, "train_meta.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        job_type="push-checkpoint",
        config=meta,
    )

    art = wandb.Artifact(
        args.name,
        type="model",
        description=args.description or f"Merged InternVL3-2B checkpoint from {ckpt}",
        metadata=meta,
    )
    art.add_dir(ckpt)
    run.log_artifact(art, aliases=[args.alias, "latest"])
    run.finish()

    full_name = f"{args.entity or ''}/{args.project}/{args.name}:{args.alias}".lstrip("/")
    print(f"[done] artifact uploaded -> {full_name}")
    print(f"[next] on Jetson inside vlm_dev container:")
    print(f"  ARTIFACT={full_name} bash trtllm/fetch_and_build.sh")


if __name__ == "__main__":
    main()
