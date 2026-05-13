# 이 파일은 preprocessed data를 split, Gaussian quantile transformation하는 방법에 대해 설명한다.

최종 산출물은 다음과 같다.

datasets/inputs/variable_group_name/
    splits/
    info.json
    train/
        identifiers.parquet
        numerical_feature_flag.parquet
        numerical_feature_value.parquet
        numerical_loss_mask.parquet
        categorical_feature.parquet
        categorical_loss_mask.parquet
    valid/
        identifiers.parquet
        numerical_feature_flag.parquet
        numerical_feature_value.parquet
        numerical_loss_mask.parquet
        categorical_feature.parquet
        categorical_loss_mask.parquet
    test/
        identifiers.parquet
        numerical_feature_flag.parquet
        numerical_feature_value.parquet
        numerical_loss_mask.parquet
        categorical_feature.parquet
        categorical_loss_mask.parquet
    gaussian_transformed/
    info.json
    train/
        identifiers.parquet
        numerical_feature_flag.parquet
        numerical_feature_value.parquet
        numerical_loss_mask.parquet
        categorical_feature.parquet
        categorical_loss_mask.parquet
    valid/
        identifiers.parquet
        numerical_feature_flag.parquet
        numerical_feature_value.parquet
        numerical_loss_mask.parquet
        categorical_feature.parquet
        categorical_loss_mask.parquet
    test/
        identifiers.parquet
        numerical_feature_flag.parquet
        numerical_feature_value.parquet
        numerical_loss_mask.parquet
        categorical_feature.parquet
        categorical_loss_mask.parquet


1. 주어진 preprocessed data를 주어진 seed (default 42) 하에 shuffle한다.
2. 주어진 비율대로 train, valid, test data로 split한다.
3. splits/에 각각을 저장한다.
 - 이 때 numerical_loss_mask와 categorical_loss_mask도 같은 row order로 함께 저장한다.
4. numerical_feature_value를 gaussian quantile transformation한다. 구체적으로는 다음과 같다.
 - 4-1. training data에 대해 gaussian quantile transformation을 만들고 해당 transformation을 함께 저장한다. 이 때, 결측과 flag를 제외한 정상치(top/bottom 포함)만 사용하여 fit한다. 결측과 flag의 numerical_feature_value는 transform하지 않고 0으로 유지한다. top/bottom으로 clip된 정상치는 valid value로 보고 transform한다.
 - 4-2. gaussian_transformed/gaussian_quantile_transformers.joblib 저장한다.
 - 4-3. train, valid, test data에 대해 numerical_feature_value를 transform한다. value에 결측과 flag는 zero-impute한다. (결측, top/bottom을 제외한 flag)
 - 4-4. loss mask는 transform하지 않고 split 원본의 값을 그대로 유지한다.
 - 4-5. gaussian_transformed/에 각각을 저장한다.
5. info에는 preprocessed data의 info와 함께 shuffle seed, split ratio, source_preprocessed_info, split sizes, row order policy, Gaussian quantile transformer path, fit rule을 포함한다.
