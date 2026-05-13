# 이 파일은 harmonized data를 preprocess하는 방법에 대해 설명한다.

주어진 harmonized data와 variable_list, variable_dictionary.csv, value_dictionary.csv를 이용해 데이터를 전처리한다. 최종산출물은 다음과 같다.

preprocessed/
  identifiers.parquet
  numerical_feature_flag.parquet
  numerical_feature_value.parquet
  numerical_loss_mask.parquet
  categorical_feature.parquet
  categorical_loss_mask.parquet
  info.json

# 데이터 확인
1. variable_list의 각 variable이 variable_dictionary.csv의 variable_name에 명시돼있는지 확인한다.
2. 각 variable의 variable_type이 [identifier, numerical, categorical] 중 하나임을 확인힌다. (error raise)
3. variable_type이 categorical일 경우 해당 variable_name이 value_dictionary.csv에 명시돼있음을 확인한다. (error raise)
4. value_dictionary.csv에 명시된 순서는 value 정렬 순서가 아니라 CSV row order를 의미한다. 단 결측의 경우 첫번째 class (0)을 할당한다. 구체적인 방법은 아래에 기술되어있다. 이후 flag/class 할당은 variable_name별로 filtering한 뒤 원래 CSV row order를 유지하여 수행한다.
5. variable_type에 따라 아래와 같이 전처리한다.

# identifier
1. identifiers로 별도로 저장한다. 그 순서가 나머지 데이터 (numerical_feature_flag, numerical_feature_value, numerical_loss_mask, categorical_feature, categorical_loss_mask)의 순서와 일치해야한다.

# numerical
1. numerical data의 경우 그 값이 numerical value 또는 top, bottom, 비해당, 결측 등의 flag일 수 있다. flag들은 value_dictionary.csv에 명시돼있다.
2. numerical data의 preprocessed data는 numerical_feature_flag, numerical_feature_value, numerical_loss_mask로 이루어진다. numerical_feature_flag와 numerical_loss_mask는 int이며 numerical_feature_value는 float이다.
3. 결측의 경우 다음과 같이 판단한다.
 - pd.NA등 값이 없을 경우
 - value_dictionary에 "모름" 또는 "무응답"의 문구를 포함하는 value_description이 있으면서 "비해당"이라는 문구가 없을 경우 (substring match)
4. 결측의 경우 numerical_feature_flag = 0으로 처리한다. numerical_feature_value로 = 0으로 처리한다. (zero-imputation)
5. 나머지 flag중 top, bottom이 아닌 경우 순서대로 numerical_feature_flag를 할당하고 numerical_feature_value에 대해 zero-imputation한다.
6. [(1) 결측, (2) top, bottom을 제외한 flag]가 아닐 경우 max_flag + 1을 numerical_feature_flag에 할당하고 numerical_feature_value에 top, bottom으로 clip된 값을 전달한다. 예를들어 반드시 할당되는 0=결측만 있을 경우 numerical_feature_flag=1은 valid value를 의미한다.
7. numerical_loss_mask는 numerical_feature_flag가 해당 variable의 valid_value_flag와 같으면 1, 아니면 0으로 처리한다. 즉 top/bottom으로 clip된 정상치는 loss 대상이며, 결측과 top/bottom 외 flag는 loss에서 제외한다.
8. numerical_feature_flag, numerical_feature_value, numerical_loss_mask를 별도의 파일로 저장한다.
9. info에 각 numerical variable에 대한 maximum flag와 valid_value_flag를 저장한다.

# categorical
1. categorical data의 경우 최종 산출물은 categorical_feature와 categorical_loss_mask이며 int이다.
2. categorical data의 경우 그 값이 결측인지만 판단한다.
3. 결측의 판단 기준은 다음과 같다.
 - pd.NA등 값이 없을 경우
 - value_dictionary에 "모름" 또는 "무응답"의 문구를 포함하는 value_description이 있으면서 "비해당"이라는 문구가 없을 경우
4. 결측의 경우 categorical_feature = 0 로 처리한다. 비해당의 경우도 일반적인 class로 처리한다.
5. 나머지의 경우 value_dictionary에 명시된 순서대로 categorical_feature를 할당한다.
6. categorical_loss_mask는 categorical_feature = 0이면 0, 그 외에는 1로 처리한다.
7. info에 각 categorical variable에 대한 n_class (max value)를 저장한다.
