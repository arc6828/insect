# Official Editorial Decision & Comments from SUJST (Suranaree Journal of Science and Technology)

**Submission ID:** `17209`  
**Authors:** Daorathar Weerapan, Natradee Anupong, Chavalit Koweerawong  
**Manuscript Title (Version 2 submitted to SUJST):** *"ARCHITECTURE-DEPENDENT EFFECTS OF FINE-TUNING ON RICE INSECT PEST CLASSIFICATION: A COMPARISON OF MOBILENETV2, EFFICIENTNETB0, AND RESNET50V2"*  
**Journal:** *Suranaree Journal of Science and Technology (SUJST)*  
**Editorial Decision:** **Decline Submission / Reject**

---

## 1. Original Editorial Decision Letter (English)

> **daorathar Weerapan, Natradee Anupong, Chavalit Koweerawong:**
>
> We have reached a decision regarding your submission to *Suranaree Journal of Science and Technology*, *"ARCHITECTURE-DEPENDENT EFFECTS OF FINE-TUNING ON RICE INSECT PEST CLASSIFICATION: A COMPARISON OF MOBILENETV2, EFFICIENTNETB0, AND RESNET50V2"*.
>
> Our decision is to: **Decline Submission**
>
> ---
>
> `17209 / daorathar Weerapan et al. / ARCHITECTURE-DEPENDENT EFFECTS OF FINE-TUNING ON RICE INSECT PEST CLASSIFICATION: A COMPARISON OF MOBILENETV2, EFFICIENTNETB0, AND RESNET50V2`
>
> `--"decline submission"--"multiple weaknesses"`
>
> `LUT-BASED STRUCTURAL OBFUSCATION TO PREVENT SAT ATTACKS AND IMPROVE HARDWARE SECURITY`
>
> **Section Editor's Comment**
>
> Thank you for submitting the manuscript. After editorial evaluation, several concerns were identified regarding the experimental design and reliability of the reported results.
>
> **1. Unclear experimental setting and data partitioning**  
> The experimental procedure does not clearly explain how the training, validation, and testing datasets are used. In particular, it is unclear whether the validation set is repeatedly used to tune the model at each training epoch. If so, a separate and independent test set should be prepared to evaluate the final derived model and provide an unbiased assessment of its generalization performance.
>
> **2. Unclear handling of class imbalance**  
> The manuscript does not adequately explain how imbalanced classes are handled during model training and evaluation. This issue may affect the reliability of the reported performance, particularly if the model favors the majority class. Appropriate imbalance-handling strategies and class-specific evaluation metrics should be considered.
>
> **3. Weak conclusion**  
> The conclusion does not clearly summarize the main findings or demonstrate the effectiveness of the proposed LUT-based structural obfuscation against SAT attacks. The security benefits, limitations, and practical implications should be discussed more clearly based on the experimental evidence.
>
> **Decision:** Reject  
> **Resubmission:** Resubmission of the current manuscript is not recommended.
>
> Sincerely,  
> Editorial Team  
> Suranaree Journal of Science and Technology

---

## 2. ข้อสังเกตสำคัญและคำแปลภาษาไทย (วิเคราะห์สำหรับเตรียม Paper Version 3)

### ⚠️ ข้อสังเกตสำคัญมาก: กองบรรณาธิการ SUJST ก๊อปปี้ข้อความจากบทความอื่นปนมา
ในอีเมลแจ้งผลของ SUJST มี **ความผิดพลาดฝั่ง Section Editor เองอย่างชัดเจน** ในหัวข้อและข้อที่ 3:
- มีชื่อบทความของงานวิจัยอื่นแทรกอยู่: `"LUT-BASED STRUCTURAL OBFUSCATION TO PREVENT SAT ATTACKS AND IMPROVE HARDWARE SECURITY"` (งานด้าน Hardware Security)
- ใน **ข้อที่ 3 (Weak conclusion)** บรรณาธิการเผลอวางคอมเมนต์ของบทความ Hardware Security เรื่อง *"LUT-based structural obfuscation against SAT attacks"* ลงมาในอีเมลของท่าน
- *หมายเหตุ:* อย่างไรก็ตาม ในต้นฉบับ Version 2 ที่ส่งไป ส่วนของ *Conclusions* (หน้า 11) มีข้อความคำสั่งค้างอยู่จริง (`"State conclusion (do not This study evaluated..."`) ซึ่งอาจทำให้บรรณาธิการมองว่าบทสรุปยังไม่เรียบร้อยและปัดตกไปพร้อมกัน

---

### คำแปลความเห็นที่เป็นเนื้อหาจริงของงานท่าน (ข้อ 1 และ ข้อ 2)

1. **ความไม่ชัดเจนของการตั้งค่าการทดลองและการแบ่งชุดข้อมูล (Unclear experimental setting and data partitioning):**
   * **ความเห็น SUJST:** ขั้นตอนการทดลองไม่ได้อธิบายให้ชัดเจนว่าชุดข้อมูล Train, Validation และ Test ถูกนำมาใช้อย่างไร โดยเฉพาะอย่างยิ่งไม่ชัดเจนว่า Validation Set ถูกนำมาใช้ซ้ำเพื่อปรับจูนโมเดลในทุก Epoch หรือไม่ หากเป็นเช่นนั้น ควรจัดเตรียม **Independent Test Set ที่แยกต่างหาก** เพื่อประเมินโมเดลสุดท้ายอย่างเป็นกลาง (Unbiased assessment)
   * **สถานะใน `insect_v2.ipynb`:** ✅ **แก้แล้ว 100%** โดยเปลี่ยนมาแบ่งแบบ Stratified เป็น **Train 70% / Validation 15% / Held-out Independent Test 15%**

2. **ความไม่ชัดเจนในการจัดการความไม่สมดุลของคลาส (Unclear handling of class imbalance):**
   * **ความเห็น SUJST:** ต้นฉบับยังไม่ได้อธิบายอย่างเพียงพอว่าจัดการกับความไม่สมดุลของคลาส (Class imbalance 11.5:1) อย่างไร **ทั้งในขั้นตอนการฝึกสอน (Training)** และ **การประเมินผล (Evaluation)** ซึ่งอาจทำให้โมเดลเอนเอียงไปทางคลาสที่มีข้อมูลเยอะ (Majority class) ควรพิจารณากลยุทธ์รับมือความไม่สมดุลและตัวชี้วัดรายคลาส
   * **สถานะและสิ่งที่ต้องทำเพิ่มสำหรับ Version 3:**
     * *ด้าน Evaluation:* ใน Version 2 และ `insect_v2.ipynb` มี **Macro-F1, MCC, Cohen's $\kappa$ และ Per-class Precision/Recall/F1** ครบแล้ว
     * *ด้าน Training (จุดใหม่ที่ควรเพิ่ม!):* ที่ผ่านมาเรา **ยังไม่ได้ใช้ `class_weight`** หรือกลยุทธ์จัดการ Imbalance ในขั้นตอน `model.fit()` (เช่น `compute_class_weight('balanced')` หรือ Focal Loss) — สำหรับ **Paper Version 3** แนะนำให้เพิ่มคำอธิบายเหตุผลหรือทดสอบเปรียบเทียบ `class_weight` ใน `insect_v2.ipynb` เพิ่มอีก 1 เงื่อนไข จะตอบโจทย์ข้อ 2 ของ SUJST ได้อย่างสมบูรณ์แบบครับ

3. **บทสรุปอ่อน (Weak conclusion):**
   * **สถานะสำหรับ Version 3:** แม้ข้อความเรื่อง SAT attacks จะเป็นความผิดพลาดของ Editor SUJST เอง แต่ใน Version 3 ต้องลบคำว่า `State conclusion (do not` ออก และเขียน *Conclusions* ใหม่ให้คมชัด อ้างอิงตัวเลขจาก Independent Test Set, ผลทดลอง BatchNorm, McNemar's test, และ TFLite benchmark ให้ครบถ้วน
