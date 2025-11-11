import numpy as np
import pandas as pd
from typing import Dict, List, Any
import os
from util import _create_child_vector, _evaluate_vector, _reduce_population, _evaluate_config


def _minmax_norm(arr):
    arr = np.asarray(arr, dtype=float)
    lo, hi = np.min(arr), np.max(arr)
    denom = (hi - lo) if (hi - lo) > 0 else 1.0
    return (arr - lo) / denom

def run_sms_emoa(df: pd.DataFrame, cs, pop_size: int, n_gen: int, target_name: str) -> pd.DataFrame:
    results: List[Dict[str, Any]] = []

    # 1) 초기 개체 생성
    for _ in range(pop_size):
        config = cs.sample_configuration()
        config_dict = config.get_dictionary()
        res = _evaluate_config(config, df, target_name)
        results.append({
            "config": config_dict,
            "accuracy": res.get("accuracy", 0.0),
            "runtime":  res.get("runtime",  1.0),
        })

    # 2) 세대 반복
    for _ in range(n_gen):
        # 자식 생성/평가
        child_vec = _create_child_vector(results, cs)
        acc, rt, config_dict = _evaluate_vector(child_vec, cs, df, target_name)

        results.append({"config": config_dict, "accuracy": acc, "runtime": rt})

        # === 정규화 + 최소화로 변환해서 축소 ===
        acc_list = [ind["accuracy"] for ind in results]
        rt_list  = [ind["runtime"]  for ind in results]

        # 목적을 최소화로 맞추기: f1 = 1-accuracy, f2 = runtime
        f1 = 1.0 - np.array(acc_list, dtype=float)
        f2 = np.array(rt_list, dtype=float)

        # 세대 내 정규화 (0~1)
        f1n = _minmax_norm(f1)
        f2n = _minmax_norm(f2)

        # reduce에 넘길 사전 (정규화된 최소화 목적 사용)
        values_dict = {
            str(i): {
                "config": results[i]["config"],
                # ↓ reduce에서 쓰일 목적치 (이름은 util 구현과 맞춰주세요)
                "accuracy": 1.0 - f1n[i],  # 내부가 '정확도는 클수록 좋다'로 가정한다면 이렇게 뒤집어서 전달
                "runtime":  f2n[i],        # 작을수록 좋음(정규화)
                # 축소 후 원래 값 복원을 위해 저장
                "raw_accuracy": results[i]["accuracy"],
                "raw_runtime":  results[i]["runtime"],
            }
            for i in range(len(results))
        }

        # 참고: _reduce_population이 pop_size로 줄여준다고 가정
        reduced_dict = _reduce_population(values_dict)

        # 원래(비정규화) 값으로 복원
        results = [{
            "config": v["config"],
            "accuracy": v.get("raw_accuracy", 0.0),
            "runtime":  v.get("raw_runtime", 1.0),
        } for v in reduced_dict.values()]

        # 혹시라도 줄이지 못했다면 pop_size로 슬라이스
        if len(results) > pop_size:
            results = results[:pop_size]

    return pd.DataFrame(results)


def run_multiple_sms_emoa(df, cs, pop_size, n_gen, target_name, n_runs=5):
    all_runs = []
    os.makedirs("results", exist_ok=True)
    for run_id in range(n_runs):
        print(f"\n=== Run {run_id+1}/{n_runs} (SMS-EMOA) ===")
        result = run_sms_emoa(df, cs, pop_size, n_gen, target_name)
        file_path = f"results/sms_emoa_run{run_id+1}.csv"
        result.to_csv(file_path, index=False)
        print(f"✅ Saved: {file_path}")
        all_runs.append(result)
    return all_runs
