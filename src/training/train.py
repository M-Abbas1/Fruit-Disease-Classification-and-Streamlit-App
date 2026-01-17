import os, json, tensorflow as tf
from src.data.datamodule import get_datasets
from src.models.efficientnet import build_efficientnet
from src.utils.helpers import ensure_dirs

def train(config):
    train_ds, val_ds, class_names = get_datasets(
        config["data"]["train_dir"], config["data"]["valid_dir"],
        tuple(config["data"]["image_size"]), config["data"]["batch_size"], config["data"]["seed"]
    )
    num_classes = len(class_names)

    artifact_dir = config["artifacts"]["artifact_dir"]
    ckpt_dir = os.path.join(artifact_dir, "/checkpoints")
    tb_dir   = os.path.join("/tensorboard")
    ensure_dirs(ckpt_dir, tb_dir)

    with open(os.path.join(artifact_dir, "class_names.json"), "w") as f:
        json.dump(class_names, f, indent=2)

    model = build_efficientnet(
        num_classes=num_classes,
        image_size=tuple(config["data"]["image_size"]),
        freeze_base=config["training"]["freeze_base"],
        augment=config["training"]["augment"],
        lr=config["training"]["lr"]
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(ckpt_dir, "best_model.keras"),
            monitor="val_accuracy", mode="max", save_best_only=True,
            save_weights_only=False, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=5,
            restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir=tb_dir)
    ]

    history = model.fit(
        train_ds, validation_data=val_ds,
        epochs=config["training"]["epochs"],
        callbacks=callbacks
    )
    return model, history, class_names
