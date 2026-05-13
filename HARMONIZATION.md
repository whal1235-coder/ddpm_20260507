# 이 파일은 knhanes와 nhanes raw data를 harmonize하는 방법에 대해 설명한다.

주어진 knhanes, nhanes raw data와 harmonization규칙을 이용해 하나로 통합된 harmonized file을 만든다. 이 떄, harmonization의 기준은 최신 knhanes data (2022-2024)로 한다.

주어진 데이터에 대해 다음과 같은 variable을 추가한다.

harmonization_is_nhanes: categorical {1: 예, 2: 아니오, 9: 모름/무응답}
harmonization_knhanes_year: categorical {2013: 2013, 2014: 2014, ..., 2024: 2024, 8888: 비해당 (nhanes 데이터), 9999: 모름/무응답}
harmonization_nhanes_year: categorical {..., 2017-2020_prepandemic: 2017-2020_prepandemic, 2023: 2021-2023, 8888: 비해당 (knhanes 데이터), 9999: 모름/무응답}
harmonization_identifier: identifier {knhanes-{year}-{ID} 또는 nhanes-{year}-{SEQN}}

harmonization_knhanes_year와 harmonization_nhanes_year의 총 n_class는 주어진 raw data에 따라 달라질 수 있다.
모름/무응답의 경우 필요 한 경우가 없지만, 다른 variable과의 통일성을 위해 둔다.
ID는 knhanes rawdata에서의 identifier variable이고 SEQN은 nhanes rawdata에서의 identifier이다.

이후 주어진 harmonization rule을 이용해 각 파일의 데이터를 통합한다.
앞으로 구체적인 harmonization rule이 구현될 예정이며, 지금은 knhanes에 한해 skip_years.csv파일이 주어져있다. 해당 파일을 읽고 명시된 variable과 연도의 데이터를 모름/무응답에 해당하는 값으로 처리한다.

최종 산출물은 harmonized_data.parquet, info.json, variable_dictionary.csv, value_dictionary.csv로 한다. variable_dictionary.csv와 value_dictionary.csv는 datasets/raw/variable_dictionary.xlsx와 datasets/raw/value_dictionary.xlsx에 추가한 varible들 (harmonization_is_nhanes, harmonization_knhanes_year, harmonization_nhanes_year, harmonization_identifier)을 추가하여 작성한다.