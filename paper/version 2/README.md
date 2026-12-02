# Paper Version 2 (Corresponding to `insect_v2.ipynb`)

โฟลเดอร์นี้สำหรับจัดทำต้นฉบับบทความ **Version 2** ที่ใช้ผลการทดลองชุดใหม่จากสมุดบันทึก [insect_v2.ipynb](file:///d:/colab/insect/insect_v2.ipynb) (โฟลเดอร์ผลลัพธ์ `outputs_v2/`)

## ลำดับเวอร์ชันของบทความ
- **`version 0`:** ต้นฉบับที่ส่ง *JCST* (ใช้ผลจาก `insect.ipynb` v1)
- **`version 1.1`:** ต้นฉบับที่จัดรูปแบบส่ง *SUJST* (ใช้ผลจาก `insect.ipynb` v1)
- **`version 1.2`:** บันทึกคอมเมนต์จริงจาก *SUJST* ([sujst_actual_comments.md](file:///d:/colab/insect/paper/version%201.2/sujst_actual_comments.md))
- **`version 2` (โฟลเดอร์นี้):** ต้นฉบับใหม่ที่ใช้ผลจากการทดลองที่อัปเกรดแล้วใน [insect_v2.ipynb](file:///d:/colab/insect/insect_v2.ipynb)

## รายการผลลัพธ์จาก `outputs_v2/` ที่จะนำมาใส่ใน Version 2
1. **Dataset Quality & De-duplication:** `dataset_quality_report.json`, `table1_dataset_composition_v2.csv`
2. **Independent Test Set (70:15:15) & BatchNorm Ablation:** `model_comparison_summary.csv`, `training_curves_v2.png`
3. **Statistical Reliability:** `mcnemar_tests.csv` (และ `multi_seed_summary.csv` หากเลือก 3 Seeds)
4. **Per-Class & Taxonomic Error Analysis:** `table4_per_class_metrics_v2.csv`, `confusion_matrix_v2.png`, `per_class_f1_v2.png`, `taxonomic_error_analysis.json`, `taxonomic_errors_v2.png`
5. **TFLite Post-Conversion Benchmark:** `tflite_benchmark.json`
6. **Class Imbalance Handling (จากคอมเมนต์ SUJST ข้อ 2):** อธิบายให้ชัดเจนทั้งด้าน Training และ Evaluation (Macro-F1, MCC, Per-class metrics)
