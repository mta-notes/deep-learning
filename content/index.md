---
title: למידה עמוקה
description: סיכומי הקורס למידה עמוקה (Deep Learning), סמסטר א' תשפ"ז, אצל ראיד סעאבנה.
---

סיכומי הקורס **למידה עמוקה (Deep Learning)**, סמסטר א' תשפ"ז, אצל ראיד סעאבנה. הסיכומים נכתבו מתוך המצגות, התמלולים והמחברות של הקורס. כרגע יש כאן את **החלק הראשון** של הקורס, את **החלק השני**: PyTorch מבפנים ורשתות קונבולוציה, את **תחילת החלק השלישי**: סינון שיתופי ומערכות המלצה, ואת **החלק הרביעי**: רגולריזציה, אופטימיזציה ו-ResNets. שאר החלקים יתווספו בהמשך.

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
    I --> J["PyTorch מבפנים:<br/>טנזורים, Autograd, שכבות, דאטה"]
    F --> K["רשתות קונבולוציה:<br/>רשת ששומרת על מבנה התמונה"]
    J --> K
    F --> L["סינון שיתופי:<br/>ללמוד טעם מהתנהגות, ולהמליץ"]
    J --> L
    J --> M["רגולריזציה ואופטימיזציה:<br/>לגרום לרשת עמוקה ללמוד, ולא לשנן"]
    K --> M
    M --> N["רשתות ResNet:<br/>ללמוד רק את ההפרש,<br/>ולהגיע ל-152 שכבות"]
    K --> N
```

## מה יש כאן

1. **יסודות.** [[01-foundations/01-why-learn-from-examples|למה בכלל ללמוד מדוגמאות]], [[01-foundations/02-the-artificial-neuron|הנוירון המלאכותי]], ו[[01-foundations/03-the-learning-model|מודל הלמידה]], שהוא העמוד המרכזי של כל הקורס. אחריהם: [[01-foundations/04-regression-and-classification|רגרסיה וסיווג]], [[01-foundations/05-representation|עניין הייצוג]] ו[[01-foundations/06-data-and-generalization|הדאטה וההכללה]].
2. **רשתות נוירונים.** [[02-neural-networks/07-from-neuron-to-network|איך מחברים נוירונים לרשת]], [[02-neural-networks/08-activation-functions|למה צריך פונקציית אקטיבציה]], ו[[02-neural-networks/09-llm|מה קורה בתוך מודל שפה]].
3. **Fastai.** [[03-fastai/10-fastai-and-pytorch|הכלים]], [[03-fastai/11-is-it-a-bird|המודל הראשון]], [[03-fastai/12-datablock|DataBlock]] ו[[03-fastai/13-choosing-a-model|בחירת מודל]].
4. **מימוש מאפס.** [[04-from-scratch/14-gradient-descent|Gradient Descent]], [[04-from-scratch/15-linear-regression|רגרסיה עם נוירון אחד]], [[04-from-scratch/16-hyperparameters|מה משפיע על התוצאה]], [[04-from-scratch/17-binary-classification|סיווג בינארי]] ו[[04-from-scratch/18-vectorization|וקטוריזציה]].
5. **רשתות ב-PyTorch.** [[05-pytorch-networks/19-the-training-recipe|מתכון האימון]], [[05-pytorch-networks/20-mini-batches|Mini-batches]] ו[[05-pytorch-networks/21-mnist|MNIST]].
6. **PyTorch מבפנים.** [[06-pytorch-internals/22-tensors|טנזורים]], [[06-pytorch-internals/23-autograd|Autograd והגרף החישובי]], [[06-pytorch-internals/24-building-blocks|אבני הבניין של רשת]] ו[[06-pytorch-internals/25-data-to-checkpoint|מהדאטה עד מודל שמור]].
7. **רשתות קונבולוציה.** [[07-cnn/26-why-cnn|למה רשת מיוחדת לתמונות]], [[07-cnn/27-convolution|פעולת הקונבולוציה]], [[07-cnn/28-hyperparameters|גודל, צעד וריפוד]], [[07-cnn/29-layers-and-structure|Pooling, BatchNorm ומבנה הרשת]], [[07-cnn/30-learning|איך CNN לומדת]], [[07-cnn/31-code|CNN בקוד]] ו[[07-cnn/32-architectures|ארכיטקטורות מפורסמות]].
8. **סינון שיתופי.** [[08-collaborative-filtering/33-why-cf|מערכות המלצה וסינון שיתופי]], [[08-collaborative-filtering/34-neighborhood|שיטות שכנים]], [[08-collaborative-filtering/35-matrix-factorization|פירוק מטריצות]], [[08-collaborative-filtering/36-implicit-and-neural|משוב סמוי, BPR ו-NeuMF]], [[08-collaborative-filtering/37-evaluation|איך מודדים המלצות]] ו[[08-collaborative-filtering/38-real-world|מהמחברת לעולם האמיתי]].
9. **רגולריזציה, אופטימיזציה ו-ResNets.** [[09-training-and-resnets/39-diagnosis|לאבחן לפני שמתקנים]], רגולריזציה [[09-training-and-resnets/40-regularization|של המודל]] ו[[09-training-and-resnets/41-data-and-weights|דרך הדאטה והמשקלים]], [[09-training-and-resnets/42-stable-gradients|אתחול ונרמול]], [[09-training-and-resnets/43-optimizers|אופטימייזרים]], [[09-training-and-resnets/44-learning-rate|קצב הלמידה]], [[09-training-and-resnets/45-small-and-imbalanced-data|דאטה קטן ולא מאוזן]], [[09-training-and-resnets/46-hyperparameter-search|חיפוש היפר-פרמטרים]] ו[[09-training-and-resnets/47-putting-it-together|הכול ביחד]]. ועל הארכיטקטורה עצמה: [[09-training-and-resnets/48-residual-learning|למידת שארית]], [[09-training-and-resnets/49-residual-block|הבלוק ומבנה ResNet]], [[09-training-and-resnets/50-why-skips-work|למה קיצורי דרך עובדים]], [[09-training-and-resnets/51-block-evolution|איך הבלוק התפתח]], [[09-training-and-resnets/52-super-resolution|הגדלת תמונות]], [[09-training-and-resnets/53-edsr-and-losses|EDSR ומדדים]] ו[[09-training-and-resnets/54-resnet-code|ResNet בקוד]].

## איך לקרוא

- בכל עמוד, **הרעיונות הגדולים כתובים בטקסט הרגיל**. פרטי מימוש, קוד מלא וגזירות נמצאים בתיבות מקופלות: אפשר לדלג עליהן בקריאה ראשונה, ולפתוח כשצריך.
- בסוף כל עמוד יש **אמל"ק** (הנקודות החשובות) ו**ראו גם** (עמודים קשורים, גם מנושאים אחרים). הגרף בעמודה הצדדית מראה את כל הקישורים.
- מושגים כתובים בעברית ובאנגלית, כדי שיהיה קל לחפש אותם. מושג שאין לו שם מקובל בעברית כתוב באנגלית בלבד.

מצאתם טעות? בכל עמוד יש קישור "לדווח על טעות".
