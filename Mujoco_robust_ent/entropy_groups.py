"""Disjoint rollout groups for the Appendix B.3 entropy ablation."""


def rollout_groups(num_envs, group_size):
    if num_envs <= 0 or group_size <= 0 or num_envs % group_size:
        raise ValueError("entropy_rollouts must be positive and divide num_envs")
    return [range(start, start + group_size)
            for start in range(0, num_envs, group_size)]


def grouped_state_entropy(features, group_size, estimator):
    """Keep [time, environment, feature] order; never compare across groups."""
    result = features.new_zeros(features.shape[:2])
    for group in rollout_groups(features.shape[1], group_size):
        targets = features[:, group.start:group.stop]
        for env in group:
            result[:, env] = estimator(
                src_feats=features[:, env], tgt_feats=targets,
                batch=True, calc_steps=10,
            )
    return result
