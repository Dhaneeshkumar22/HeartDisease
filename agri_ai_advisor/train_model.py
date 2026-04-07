from src.model import train_model


if __name__ == "__main__":
    artifacts = train_model()
    print("Training completed.")
    print(f"Accuracy: {artifacts.metrics['accuracy']}")
    print(f"Macro F1: {artifacts.metrics['macro_f1']}")
    print(artifacts.dataset_note)
