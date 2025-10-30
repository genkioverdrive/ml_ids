import argparse
import subprocess
import sys


def run(cmd: list[str]):
	print(f"$ {' '.join(cmd)}")
	subprocess.check_call(cmd)


def main():
	ap = argparse.ArgumentParser(description="ML IDS Orchestrator")
	ap.add_argument("--prep-cicids", action="store_true", help="Preprocess CICIDS2017")
	ap.add_argument("--prep-nsl", action="store_true", help="Preprocess NSL-KDD")
	ap.add_argument("--train", choices=["cicids", "nslkdd", "all"], help="Train models")
	ap.add_argument("--serve", action="store_true", help="Run dashboard server")
	args = ap.parse_args()

	if args.prep_cicids:
		run([sys.executable, "-m", "app.clean"])
	if args.prep_nsl:
		run([sys.executable, "-m", "app.clean_nslkdd"])
	if args.train:
		sel = args.train
		if sel == "all":
			run([sys.executable, "-m", "app.pipeline", "--train", "all"])
		elif sel == "cicids":
			run([sys.executable, "-m", "app.pipeline", "--train", "cicids"])
		else:
			run([sys.executable, "-m", "app.pipeline", "--train", "nslkdd"])
	if args.serve:
		run([sys.executable, "-m", "app.dashboard"])


if __name__ == "__main__":
	main()