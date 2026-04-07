from src.model import train_model


if __name__ == "__main__":
    artifacts = train_model()
    print("Training completed.")
    print(f"Accuracy: {artifacts.metrics['accuracy']}")
    print(f"ROC-AUC: {artifacts.metrics['roc_auc']}")
    print(artifacts.dataset_note)

