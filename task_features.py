"""各任务使用的特征列表。

生效方式：列表中的特征才会进入训练和预测。
关闭某个特征时保留该行并注释掉，并写明原因，便于回溯与对比。
自身的 "{task}_baseline" 由 task_feature_columns 强制保留（构造标签和还原金额依赖它），
不需要写在此处。
"""

TASK_FEATURES = {
    "purchase": [
        # 预测时点
        # "origin_weekday",
        "origin_month",
        # "origin_day",

        # purchase 历史
        "purchase_mean_7",
        # "purchase_mean_14",
        # "purchase_mean_28",
        "purchase_mean_56",
        # "purchase_cv_7",
        # "purchase_cv_14",
        # "purchase_cv_28",
        "purchase_cv_56",
        # "purchase_trend_14",
        
        # redeem 历史
        # "redeem_mean_7",
        "redeem_mean_14",
        "redeem_mean_28",
        "redeem_mean_56",
        # "redeem_cv_7",
        # "redeem_cv_14",
        # "redeem_cv_28",
        "redeem_cv_56",
        # "redeem_trend_14",
        
        # 用户行为
        # "direct_purchase_last",
        # "direct_purchase_mean_7",
        # "direct_purchase_mean_28",
        # "share_last",
        "share_mean_7",
        "share_mean_28",
        # "consume_last",
        # "consume_mean_7",
        # "consume_mean_28",
        # "transfer_last",
        "transfer_mean_7",
        "transfer_mean_28",
        # "balance_last",
        # "balance_mean_7",
        # "balance_mean_28",
        "recorded_users_last",
        # "recorded_users_mean_7",
        # "recorded_users_mean_28",
        "consume_share_28",
        "income_share_28",
        
        # 目标日日历
        "horizon",
        "target_weekday",
        "target_month",
        "target_day",
        "target_is_weekend",
        "target_is_workday",
        # "target_is_month_start",
        # "target_is_month_end",
        "target_days_to_month_end",
        # "target_is_first_week",
        # "target_is_last_week",
        
        # 另一目标的基线
        "redeem_baseline",
    ],
    
    "redeem": [
        # 预测时点
        # "origin_weekday",
        "origin_month",
        # "origin_day",
        
        # purchase 历史
        # "purchase_mean_7",
        # "purchase_mean_14",
        # "purchase_mean_28",
        # "purchase_mean_56",
        # "purchase_cv_7",
        # "purchase_cv_14",
        # "purchase_cv_28",
        "purchase_cv_56",
        "purchase_trend_14",
        
        # redeem 历史
        # "redeem_mean_7",
        # "redeem_mean_14",
        "redeem_mean_28",
        "redeem_mean_56",
        # "redeem_cv_7",
        # "redeem_cv_14",
        "redeem_cv_28",
        "redeem_cv_56",
        # "redeem_trend_14",
        
        # 用户行为
        # "direct_purchase_last",
        # "direct_purchase_mean_7",
        # "direct_purchase_mean_28",
        # "share_last",
        "share_mean_7",
        "share_mean_28",
        # "consume_last",
        # "consume_mean_7",
        # "consume_mean_28",
        # "transfer_last",
        # "transfer_mean_7",
        "transfer_mean_28",
        "balance_last",
        "balance_mean_7",
        "balance_mean_28",
        # "recorded_users_last",
        # "recorded_users_mean_7",
        # "recorded_users_mean_28",
        "consume_share_28",
        # "income_share_28",
        
        # 目标日日历
        "horizon",
        "target_weekday",
        "target_month",
        "target_day",
        "target_is_weekend",
        "target_is_workday",
        # "target_is_month_start",
        # "target_is_month_end",
        "target_days_to_month_end",
        # "target_is_first_week",
        # "target_is_last_week",
        
        # 另一目标的基线
        "purchase_baseline",
    ],
}
