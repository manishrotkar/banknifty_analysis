from django.db import models


class RLTrainingRun(models.Model):
    run_id = models.CharField(max_length=64, unique=True)
    algorithm = models.CharField(max_length=40)
    status = models.CharField(max_length=20, default="PENDING")
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    training_samples = models.PositiveIntegerField(default=0)
    reward_total = models.FloatField(default=0)
    metrics = models.JSONField(default=dict, blank=True)
    feature_importance = models.JSONField(default=dict, blank=True)
    artifact_path = models.CharField(max_length=500, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "rl_agent_training_run"
        ordering = ["-created_at"]


class RLPrediction(models.Model):
    instrument = models.CharField(max_length=32)
    mode = models.CharField(max_length=16, default="intraday")
    timeframe = models.CharField(max_length=8)
    observed_at = models.DateTimeField()
    target_at = models.DateTimeField(null=True, blank=True)
    reference_price = models.FloatField()
    directional_score = models.FloatField()
    direction = models.CharField(max_length=16)
    probabilities = models.JSONField(default=dict)
    feature_values = models.JSONField(default=dict)
    model_version = models.CharField(max_length=64)
    training_run = models.ForeignKey(
        RLTrainingRun,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="predictions",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "rl_agent_prediction"
        ordering = ["-observed_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["instrument", "mode", "timeframe", "observed_at"],
                name="rl_pred_instrument_mode_tf_time_uniq",
            )
        ]


class RLPredictionOutcome(models.Model):
    prediction = models.OneToOneField(
        RLPrediction,
        on_delete=models.CASCADE,
        related_name="outcome",
    )
    actual_price = models.FloatField()
    actual_return_pct = models.FloatField()
    actual_direction = models.CharField(max_length=16)
    reward = models.FloatField(default=0)
    penalty = models.FloatField(default=0)
    evaluated_at = models.DateTimeField()
    metadata = models.JSONField(default=dict, blank=True)

    class Meta:
        db_table = "rl_agent_prediction_outcome"


class RLAgentExperience(models.Model):
    prediction = models.ForeignKey(
        RLPrediction,
        on_delete=models.CASCADE,
        related_name="experiences",
    )
    state = models.JSONField(default=dict)
    action = models.CharField(max_length=16)
    reward = models.FloatField(default=0)
    next_state = models.JSONField(default=dict)
    terminal = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "rl_agent_experience"
