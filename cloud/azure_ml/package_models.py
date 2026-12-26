from pathlib import Path
from shutil import copy2, rmtree


ROOT = Path(__file__).resolve().parents[2]

AZURE_DIR = ROOT / "cloud/azure_ml"

BUILD_DIR = AZURE_DIR / "build"
CODE_DIR = BUILD_DIR / "code"
ARTIFACTS_DIR = BUILD_DIR / "artifacts"


SOURCE_FILES = [

    "models/cnn/model.py",
    "models/cnn/predict_cnn.py",

    "models/regression/predict_regression.py",

    "models/classification/prepare_classification.py",
    "models/classification/predict_classification.py",

]


MODEL_FILES = [

    "models/cnn/saved/best_tuned_cnn.pt",

    "models/regression/saved/best_random_forest.joblib",

    "models/classification/saved/best_gradient_boosting_classifier.joblib",

]


def package():

    # Validate all inputs before rebuilding.

    for filename in SOURCE_FILES + MODEL_FILES:

        if not (ROOT / filename).is_file():
            raise FileNotFoundError(filename)

    # Rebuild only the generated deployment directory.

    if BUILD_DIR.exists():
        rmtree(BUILD_DIR)

    CODE_DIR.mkdir(parents=True)
    ARTIFACTS_DIR.mkdir(parents=True)

    # Include the original prediction implementations.

    for filename in SOURCE_FILES:

        source = ROOT / filename
        destination = CODE_DIR / filename

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        copy2(source, destination)

        print(f"Included code: {filename}")

    # Create Python package initialisers.

    for package_name in [

        "models",
        "models/cnn",
        "models/regression",
        "models/classification",

    ]:

        (CODE_DIR / package_name / "__init__.py").touch()

    # Include the trained model artifacts.

    for filename in MODEL_FILES:

        source = ROOT / filename

        destination = ARTIFACTS_DIR / source.name

        copy2(source, destination)

        size_mb = destination.stat().st_size / (1024 ** 2)

        print(
            f"Included model: {destination.name} "
            f"({size_mb:.2f} MB)"
        )

    copy2(
        AZURE_DIR / "score.py",
        CODE_DIR / "score.py"
    )

    print("\nDeployment package created successfully.")
    print(f"Code directory: {CODE_DIR}")
    print(f"Model directory: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    package()