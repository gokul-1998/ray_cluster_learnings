from movie_rec import train_func, MOVIE_PREPROCESSOR
import ray
from ray.air import ScalingConfig

data_url = "s3://movie-train-data-100gb/"
checkpoint_url = "s3://movie-model-checkpoints/checkpoint"

# Data ingest & preprocessing
dataset=ray.data.read_parquet(data_url)
# processed_dataset=MOVIE_PREPROCESSOR.fit_transform(dataset)

# Training
trainer=ray.train.torch.TorchTrainer(
    train_func=train_func,
    ScalingConfig=ScalingConfig(num_workers=4, use_gpu=True),
    datasets={"train": processed_dataset},
    preprocessor=MOVIE_PREPROCESSOR,
)

# Hyperparameter tuning

tuner = ray.tune.Tuner(
    trainer,
    param_space={
        "train_loop_config": {
            "lr": ray.tune.grid_search([0.1, 0.001]),
            "batch_size": ray.tune.grid_search([8, 16]),
        }
    },
)

results = tuner.fit()

results.get_best_result(metric="train_loss", mode="min").checkpoint.to_url(checkpoint_url)