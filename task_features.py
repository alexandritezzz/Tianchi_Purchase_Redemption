"""各任务使用的特征列表。

生效方式：列表中的特征才会进入训练和预测。

"{task}_baseline" 由 task_feature_columns 强制保留（构造标签和还原金额依赖它），不用写。
"""

TASK_FEATURES = {
    "purchase": [
        # 预测时点
        "origin_month",
        # purchase 历史
        "purchase_mean_7",
        "purchase_mean_56",
        "purchase_cv_56",
        # redeem 历史
        "redeem_mean_14",
        "redeem_mean_28",
        "redeem_mean_56",
        "redeem_cv_56",
        # 用户行为
        "share_mean_7",
        "share_mean_28",
        "transfer_mean_7",
        "transfer_mean_28",
        "recorded_users_last",
        "consume_share_28",
        "income_share_28",
        # 目标日日历
        "horizon",
        "target_weekday",
        "target_month",
        "target_day",
        "target_is_weekend",
        "target_is_workday",
        "target_days_to_month_end",
        # 另一目标的基线
        "redeem_baseline",
    ],
    "redeem": [
        # 预测时点
        "origin_month",
        # purchase 历史
        "purchase_cv_56",
        "purchase_trend_14",
        # redeem 历史
        "redeem_mean_28",
        "redeem_mean_56",
        "redeem_cv_28",
        "redeem_cv_56",
        # 用户行为
        "share_mean_7",
        "share_mean_28",
        "transfer_mean_28",
        "balance_last",
        "balance_mean_7",
        "balance_mean_28",
        "consume_share_28",
        # 目标日日历
        "horizon",
        "target_weekday",
        "target_month",
        "target_day",
        "target_is_weekend",
        "target_is_workday",
        "target_days_to_month_end",
        # 另一目标的基线
        "purchase_baseline",
    ],
}
