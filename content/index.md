---
title: למידה עמוקה
description: סיכומי הקורס למידה עמוקה (Deep Learning), סמסטר א' תשפ"ז, אצל ראיד סעאבנה.
---

סיכומי הקורס **למידה עמוקה (Deep Learning)**, סמסטר א' תשפ"ז, אצל ראיד סעאבנה. הסיכומים נכתבו מתוך המצגות, התמלולים והמחברות של הקורס. כרגע יש כאן את **החלק הראשון** של הקורס, ושאר החלקים יתווספו בהמשך.

## הסיפור בקצרה

הקורס בנוי **מלמעלה למטה (Top-down)**: קודם רואים מה אפשר לעשות, ואחר כך יורדים למנגנון. אבל הרעיונות עצמם נבנים זה על זה בסדר הזה:

```mermaid
flowchart TD
    A["בעיות שאין לנו אלגוריתם בשבילן<br/>(עץ בתמונה, תרגום, דיבור)"] --> B["ללמוד מדוגמאות<br/>Machine Learning"]
    B --> C["מודל הלמידה:<br/>דאטה + משפחת היפותזות + אלגוריתם"]
    C --> D["הנוירון המלאכותי<br/>sign(w·x + b)"]
    D --> E["רשת נוירונים<br/>= משפחת היפותזות עשירה"]
    C --> F["עניין הייצוג:<br/>הכול חייב להיות מספרים"]
    F --> E
    E --> G["Fastai:<br/>מודל אמיתי בכמה שורות"]
    E --> H["מימוש מאפס:<br/>Loss, Gradient Descent"]
    H --> I["PyTorch:<br/>אותו דבר, אוטומטית"]
```

## מה יש כאן

1. **יסודות.** [[01-foundations/01-why-learn-from-examples|למה בכלל ללמוד מדוגמאות]], [[01-foundations/02-the-artificial-neuron|הנוירון המלאכותי]], ו[[01-foundations/03-the-learning-model|מודל הלמידה]], שהוא העמוד המרכזי של כל הקורס. אחריהם: [[01-foundations/04-regression-and-classification|רגרסיה וסיווג]], [[01-foundations/05-representation|עניין הייצוג]] ו[[01-foundations/06-data-and-generalization|הדאטה וההכללה]].
2. **רשתות נוירונים.** [[02-neural-networks/01-from-neuron-to-network|איך מחברים נוירונים לרשת]], [[02-neural-networks/02-activation-functions|למה צריך פונקציית אקטיבציה]], ו[[02-neural-networks/03-llm|מה קורה בתוך מודל שפה]].
3. **Fastai.** [[03-fastai/01-fastai-and-pytorch|הכלים]], [[03-fastai/02-is-it-a-bird|המודל הראשון]], [[03-fastai/03-datablock|DataBlock]], [[03-fastai/04-choosing-a-model|בחירת מודל]] ו[[03-fastai/05-exercise-1|תרגיל 1]].
4. **מימוש מאפס.** [[04-from-scratch/01-gradient-descent|Gradient Descent]], [[04-from-scratch/02-linear-regression|רגרסיה עם נוירון אחד]], [[04-from-scratch/03-hyperparameters|מה משפיע על התוצאה]], [[04-from-scratch/04-binary-classification|סיווג בינארי]] ו[[04-from-scratch/05-vectorization|וקטוריזציה]].
5. **רשתות ב-PyTorch.** [[05-pytorch-networks/01-the-training-recipe|מתכון האימון]], [[05-pytorch-networks/02-mini-batches|Mini-batches]] ו[[05-pytorch-networks/03-mnist|MNIST]].

## איך לקרוא

- בכל עמוד, **הרעיונות הגדולים כתובים בטקסט הרגיל**. פרטי מימוש, קוד מלא וגזירות נמצאים בתיבות מקופלות: אפשר לדלג עליהן בקריאה ראשונה, ולפתוח כשצריך.
- בסוף כל עמוד יש **אמל"ק** (הנקודות החשובות) ו**ראו גם** (עמודים קשורים, גם מנושאים אחרים). הגרף בעמודה הצדדית מראה את כל הקישורים.
- מושגים כתובים בעברית ובאנגלית, כדי שיהיה קל לחפש אותם. מושג שאין לו שם מקובל בעברית כתוב באנגלית בלבד.

מצאתם טעות? בכל עמוד יש קישור "לדווח על טעות".
