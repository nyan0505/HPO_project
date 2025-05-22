# TODO include imports here
def evaluate_configs(
    pairs: list[tuple[int, dict]],
    plot_dicts: dict[int, list[float]],
) -> list[tuple[int, dict, dict]]:
    configs = [cfg for _, cfg in pairs]
    evals = bench.objective_function(configs)

    results: list[tuple[int, dict, dict]] = []
    for (idx, cfg), eval_ in zip(pairs, evals):
        plot_dicts[idx].append(eval_["acc"])
        results.append((idx, cfg, eval_))
    return results


def top_k(
    triples: list[tuple[int, dict, dict]],
    k: int,
    metric: str = "acc",
) -> list[tuple[int, dict, dict]]:
    return sorted(triples, key=lambda t: t[2][metric], reverse=True)[:k]


def _compute_num_rungs(n_configs: int, eta: float) -> int:
    assert 0.0 < eta < 1.0
    rungs = 1
    n = n_configs
    while n > 1:
        n = max(1, int(np.ceil(n * eta)))
        rungs += 1
    return rungs


def successive_halving(
    cs,
    bench,
    n_configs: int,
    eta: float = 0.25,
    min_train_size: float = 0.03,
    min_candidates: int = 10,
    sampler=random_search_sampling_all_configs,
) -> tuple[tuple[int, dict, dict], dict[int, list[float]], tuple[float, ...]]:
    num_rungs = _compute_num_rungs(n_configs, eta)
    train_sizes = tuple(np.linspace(min_train_size, 1.0, num_rungs))

    confs = sampler(cs, n_configs)
    plot_dicts: dict[int, list[float]] = {i: [] for i in range(len(confs))}
    for cfg in confs:
        cfg["trainsize"] = train_sizes[0]

    pairs: list[tuple[int, dict]] = list(enumerate(confs))
    pool = evaluate_configs(pairs, plot_dicts)

    rung = 0
    while rung < num_rungs - 1 and len(pool) >= min_candidates:
        k = max(1, int(np.ceil(len(pool) * eta)))  # keep at least one
        pool = top_k(pool, k)

        rung += 1
        next_size = train_sizes[rung]
        for _, cfg, _ in pool:
            cfg["trainsize"] = next_size

        pairs = [(idx, cfg) for idx, cfg, _ in pool]
        pool = evaluate_configs(pairs, plot_dicts)

    winner = max(pool, key=lambda t: t[2]["acc"])

    if rung < num_rungs - 1:
        idx, cfg, _ = winner
        for next_size in train_sizes[rung + 1 :]:
            cfg["trainsize"] = next_size
            winner = evaluate_configs([(idx, cfg)], plot_dicts)[0]  # update winner

    return winner, plot_dicts, train_sizes


def plot_halving_paths(
    plot_dicts: dict[int, list[float]],
    train_sizes: tuple[float, ...],
    winner_idx: int | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(16, 9))

    x_rungs = np.arange(len(train_sizes))
    ax.set_xticks(x_rungs)
    ax.set_xticklabels([f"{s:.2f}" for s in train_sizes])
    ax.set_xlabel("train size (fraction of full data)")
    ax.set_ylabel("validation accuracy")

    for idx, accs in plot_dicts.items():
        xs = x_rungs[: len(accs)]
        if len(accs) == 1:
            ax.scatter(xs[0], accs[0], alpha=0.4, s=20)
        else:
            style = dict(marker="o", alpha=0.6)
            if idx == winner_idx:
                style.update(linewidth=2.5, label=f"winner {idx}", alpha=1.0)
            ax.plot(xs, accs, **style)

    if winner_idx is not None:
        ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()


n_initial = 64
eta = 0.5

winner, history, train_sizes = successive_halving(
    cs,
    bench,
    n_initial,
    eta=eta,
)

print(f"Best configuration idx={winner[0]}, acc={winner[2]['acc']:.4f}")
plot_halving_paths(history, train_sizes, winner_idx=winner[0])
