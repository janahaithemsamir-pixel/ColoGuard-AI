import copy
from pathlib import Path

import torch


def run_epoch(model, loader, criterion, optimizer, device, training=True):

    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):

        for images, labels in loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += batch_size

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


def train_model(
    model,
    loaders,
    criterion,
    optimizer,
    device,
    epochs,
    patience,
    checkpoint_path
):

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": []
    }

    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):

        print(f"\nEpoch {epoch + 1}/{epochs}")

        train_loss, train_accuracy = run_epoch(
            model,
            loaders["train"],
            criterion,
            optimizer,
            device,
            training=True
        )

        validation_loss, validation_accuracy = run_epoch(
            model,
            loaders["validation"],
            criterion,
            optimizer,
            device,
            training=False
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)

        history["validation_loss"].append(validation_loss)
        history["validation_accuracy"].append(validation_accuracy)

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f}"
        )

        print(
            f"Validation Loss: {validation_loss:.4f} | "
            f"Validation Accuracy: {validation_accuracy:.4f}"
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())

            torch.save(best_state, checkpoint_path)

            epochs_without_improvement = 0

            print("Best model checkpoint saved.")

        else:

            epochs_without_improvement += 1

            print(
                "No validation improvement:",
                epochs_without_improvement,
                "/",
                patience
            )

        if epochs_without_improvement >= patience:

            print("Early stopping triggered.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)

    print("\nTraining finished.")
    print("Best validation loss:", round(best_validation_loss, 4))
    print("Checkpoint:", checkpoint_path)

    return model, history
