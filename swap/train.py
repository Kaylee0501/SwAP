"""Run the SwAP recipe using verl's PPO trainer."""

import hydra


@hydra.main(version_base=None, config_path="configs", config_name="swap_1_5b")
def main(config):
    # Lazy imports keep --cfg job / --help usable without starting Ray or a GPU.
    import ray
    from verl.trainer.main_ppo import run_ppo

    try:
        run_ppo(config)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
