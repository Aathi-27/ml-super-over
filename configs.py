"""Model configs, shared by the sweep and the day-of driver.

A: original settings.
B: heavy regularisation, fewer leaves - the best config on the public baseline.
C: B without the raw player-id categoricals.
D: no ids, deeper trees, stronger L2.
"""
CONFIGS = {
    "A": dict(learning_rate=0.05, num_leaves=63, min_child_samples=60,
              feature_fraction=0.75, bagging_fraction=0.85, bagging_freq=1,
              lambda_l2=2.0, max_cat_threshold=32, cat_smooth=20),
    "B": dict(learning_rate=0.04, num_leaves=31, min_child_samples=200,
              feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=10.0, max_cat_threshold=16, cat_smooth=50,
              min_data_per_group=200),
    "C": dict(learning_rate=0.04, num_leaves=31, min_child_samples=200,
              feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=10.0, max_cat_threshold=16, cat_smooth=50,
              min_data_per_group=200, drop_ids=True),
    "D": dict(learning_rate=0.03, num_leaves=127, min_child_samples=120,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=20.0, max_cat_threshold=16, cat_smooth=50,
              min_data_per_group=150, drop_ids=True),
}
