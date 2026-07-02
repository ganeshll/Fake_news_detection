# Research Results Summary

## logistic_regression
- accuracy: 0.9955456570155902
- precision: 0.994408201304753
- recall: 0.996265172735761
- f1: 0.9953358208955224
- roc_auc: 0.9999144532884137

## logistic_regression_robustness
- clean_f1: 0.9953358208955224
- adversarial_f1: 0.9900549900549901
- degradation: 0.0052808308405323245

## logistic_regression_bias
- metric_gap: 0.0059621032304782995
- grouped_metrics: [{'group': '(0.999, 79.0]', 'accuracy': 0.9966273187183811, 'precision': 0.9957416607523066, 'recall': 0.998576512455516, 'f1': 0.9971570717839374, 'roc_auc': None}, {'group': '(79.0, 83.0]', 'accuracy': 0.9945008460236887, 'precision': 0.9951757408683667, 'recall': 0.9958620689655172, 'f1': 0.9955187866253016, 'roc_auc': None}, {'group': '(83.0, 87.0]', 'accuracy': 0.9946855624446412, 'precision': 0.9922705314009662, 'recall': 0.9961202715809894, 'f1': 0.9941916747337851, 'roc_auc': None}, {'group': '(87.0, 104.0]', 'accuracy': 0.9964753272910373, 'precision': 0.9924433249370277, 'recall': 0.9899497487437185, 'f1': 0.9911949685534591, 'roc_auc': None}]

## naive_bayes
- accuracy: 0.9752783964365256
- precision: 0.9751988769302761
- recall: 0.972922502334267
- f1: 0.9740593596634728
- roc_auc: 0.9973254350008033

## naive_bayes_robustness
- clean_f1: 0.9740593596634728
- adversarial_f1: 0.9714085657602988
- degradation: 0.00265079390317402

## naive_bayes_bias
- metric_gap: 0.019017466807676464
- grouped_metrics: [{'group': '(0.999, 79.0]', 'accuracy': 0.9734401349072512, 'precision': 0.9806590257879656, 'recall': 0.9743772241992883, 'f1': 0.9775080328454123, 'roc_auc': None}, {'group': '(79.0, 83.0]', 'accuracy': 0.9678510998307953, 'precision': 0.9764216366158114, 'recall': 0.9710344827586207, 'f1': 0.9737206085753803, 'roc_auc': None}, {'group': '(83.0, 87.0]', 'accuracy': 0.9778565101860053, 'precision': 0.9720885466794995, 'recall': 0.979631425800194, 'f1': 0.9758454106280193, 'roc_auc': None}, {'group': '(87.0, 104.0]', 'accuracy': 0.9833836858006042, 'precision': 0.9596977329974811, 'recall': 0.957286432160804, 'f1': 0.9584905660377359, 'roc_auc': None}]

## svm
- accuracy: 0.9989977728285078
- precision: 0.9988331388564761
- recall: 0.9990662931839402
- f1: 0.9989497024156845
- roc_auc: 0.9999882193081662

## svm_robustness
- clean_f1: 0.9989497024156845
- adversarial_f1: 0.9896397457028491
- degradation: 0.00930995671283541

## svm_bias
- metric_gap: 0.0020273614555065267
- grouped_metrics: [{'group': '(0.999, 79.0]', 'accuracy': 0.9983136593591906, 'precision': 0.9971611071682044, 'recall': 1.0, 'f1': 0.9985785358919688, 'roc_auc': None}, {'group': '(79.0, 83.0]', 'accuracy': 0.9991539763113367, 'precision': 1.0, 'recall': 0.9986206896551724, 'f1': 0.9993098688750862, 'roc_auc': None}, {'group': '(83.0, 87.0]', 'accuracy': 0.9995571302037201, 'precision': 1.0, 'recall': 0.9990300678952473, 'f1': 0.9995147986414362, 'roc_auc': None}, {'group': '(87.0, 104.0]', 'accuracy': 0.998992950654582, 'precision': 0.9974874371859297, 'recall': 0.9974874371859297, 'f1': 0.9974874371859297, 'roc_auc': None}]
