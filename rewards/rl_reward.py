from rewards.code_reward import reward_fn_code
from rewards.math_reward import reward_fn_math
from typing import Union, List
import json


def reward_fn(
    data_source: str, llm_solution: str, ground_truth: Union[str, List[str], dict], extra_info={}, disable_multiprocessing: bool = False, **kwargs):
    if data_source in ["code_contests", "livecodebench", "livecodebench_v6"]:
        try:
            ground_truth = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
        except (json.JSONDecodeError, TypeError):
            return False
        return reward_fn_code(data_source, llm_solution, ground_truth, disable_multiprocessing=disable_multiprocessing, **kwargs)
    elif "aime" in data_source or "hmmt" in data_source:
        return reward_fn_math(data_source, llm_solution, ground_truth, **kwargs)
    else:
        raise ValueError(f"Unsupported data source: {data_source}")