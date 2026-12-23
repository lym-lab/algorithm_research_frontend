# A_T payload diagnosis summary

generated_at: 2026-11-21T15:10:19.499659+00:00

## test:5694-64029-0028 (6.06s)

| source | detector | unique bits | exact match | mean bit acc | presence min..max | varying bit positions |
|---|---|---:|---:|---:|---|---|
| base | base_det | 8 | 8/8 | 1.000 | 1.000..1.000 | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] |
| base | adapted_det | 8 | 8/8 | 1.000 | 1.000..1.000 | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] |
| at_raw | base_det | 1 | 0/8 | 0.492 | 0.681..0.760 | [] |
| at_raw | adapted_det | 4 | 0/8 | 0.508 | 1.000..1.000 | [12, 14] |
| at_constrained | base_det | 4 | 0/8 | 0.516 | 0.470..0.488 | [0, 5] |
| at_constrained | adapted_det | 3 | 0/8 | 0.516 | 0.928..0.929 | [13, 15] |
| at_capped | base_det | 4 | 0/8 | 0.516 | 0.470..0.488 | [0, 5] |
| at_capped | adapted_det | 3 | 0/8 | 0.516 | 0.928..0.929 | [13, 15] |

| composer | detector | unique bits | exact match | mean bit acc | mean gain |
|---|---|---:|---:|---:|---:|
| base_enc+base_msg+base_dec | base_det | 8 | 8/8 | 1.000 | 0.0004146 |
| base_enc+base_msg+base_dec | adapted_det | 8 | 8/8 | 1.000 | 0.0004146 |
| base_enc+adapted_msg+base_dec | base_det | 8 | 8/8 | 1.000 | 0.00040584 |
| base_enc+adapted_msg+base_dec | adapted_det | 8 | 8/8 | 1.000 | 0.00040584 |
| base_enc+base_msg+adapted_dec | base_det | 1 | 0/8 | 0.492 | 0.00019928 |
| base_enc+base_msg+adapted_dec | adapted_det | 4 | 0/8 | 0.508 | 0.00019928 |
| base_enc+adapted_msg+adapted_dec | base_det | 1 | 0/8 | 0.492 | 0.00019352 |
| base_enc+adapted_msg+adapted_dec | adapted_det | 4 | 0/8 | 0.508 | 0.00019352 |

## test:6241-66616-0010 (9.4s)

| source | detector | unique bits | exact match | mean bit acc | presence min..max | varying bit positions |
|---|---|---:|---:|---:|---|---|
| base | base_det | 8 | 8/8 | 1.000 | 1.000..1.000 | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] |
| base | adapted_det | 8 | 8/8 | 1.000 | 1.000..1.000 | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] |
| at_raw | base_det | 2 | 0/8 | 0.484 | 0.715..0.804 | [14] |
| at_raw | adapted_det | 1 | 0/8 | 0.492 | 1.000..1.000 | [] |
| at_constrained | base_det | 1 | 0/8 | 0.492 | 0.591..0.609 | [] |
| at_constrained | adapted_det | 2 | 0/8 | 0.492 | 0.950..0.952 | [13] |
| at_capped | base_det | 1 | 0/8 | 0.492 | 0.591..0.605 | [] |
| at_capped | adapted_det | 2 | 0/8 | 0.492 | 0.950..0.952 | [13] |

| composer | detector | unique bits | exact match | mean bit acc | mean gain |
|---|---|---:|---:|---:|---:|
| base_enc+base_msg+base_dec | base_det | 8 | 8/8 | 1.000 | 0.00035858 |
| base_enc+base_msg+base_dec | adapted_det | 8 | 8/8 | 1.000 | 0.00035858 |
| base_enc+adapted_msg+base_dec | base_det | 8 | 8/8 | 1.000 | 0.00034825 |
| base_enc+adapted_msg+base_dec | adapted_det | 8 | 8/8 | 1.000 | 0.00034825 |
| base_enc+base_msg+adapted_dec | base_det | 2 | 0/8 | 0.484 | 0.00019083 |
| base_enc+base_msg+adapted_dec | adapted_det | 2 | 0/8 | 0.484 | 0.00019083 |
| base_enc+adapted_msg+adapted_dec | base_det | 2 | 0/8 | 0.484 | 0.00018719 |
| base_enc+adapted_msg+adapted_dec | adapted_det | 1 | 0/8 | 0.492 | 0.00018719 |

