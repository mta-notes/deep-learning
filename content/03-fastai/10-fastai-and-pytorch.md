---
title: "Fastai, PyTorch ו-Jupyter"
group: "Fastai"
topic: 3
description: "גישת Top-down של הקורס, שכבות הכלים מ-PyTorch ועד Fastai, למה Fastai, ועבודה ב-Jupyter Notebook."
aliases: ["03-fastai/01-fastai-and-pytorch"]
---

## 1.1 מלמעלה למטה (Top-down)

בדרך כלל לומדים תחום כזה **מלמטה למעלה**: חודשים של מתמטיקה ותיאוריה, ורק בסוף יישומים. הקורס עושה **הפוך**: מתחילים מהתוצאות ומהיישומים, יורדים לספריות, ורק כשמבינים בשביל מה כל דבר קיים, נכנסים למתמטיקה. כך לא הולכים לאיבוד במספרים לפני שמבינים מה הם עושים.

אלה השכבות, מהבסיס עד היישום:

```mermaid
flowchart BT
    A["Math & Theory<br/>מתמטיקה ותיאוריה"] --> B["PyTorch core<br/>Tensors + Autograd"]
    B --> C["torch.nn + optim + DataLoader"]
    C --> D["Fastai<br/>high-level training abstractions"]
    D --> E["Applications<br/>NLP, vision, …"]
```

הקורס מתחיל למעלה, ב-Fastai ([[03-fastai/11-is-it-a-bird|המודל הראשון]]), ויורד: ל[[04-from-scratch/15-gradient-descent|מימוש מאפס]] עם טנזורים, ול[[05-pytorch-networks/20-the-training-recipe|רשתות ב-PyTorch]].

## 1.2 Fastai מעל PyTorch

> [!הגדרה] PyTorch ו-Fastai
> - **PyTorch:** ספריית הבסיס ללמידה עמוקה. טנזורים (מערכים רב-ממדיים, שרצים גם על GPU), חישוב נגזרות אוטומטי (Autograd), שכבות ואופטימייזרים. זו הספרייה הנפוצה ביותר במחקר, והיא עקפה את TensorFlow בשנים האחרונות.
> - **Fastai:** **מעטפת (Wrapper)** מעל PyTorch, שנבנתה כדי לפשט את הקוד, בלי לוותר על שליטה מלאה ברמה הנמוכה כשצריך.

ההבדל בולט כשמסתכלים על אותו דבר בשתי הספריות. אופטימייזר AdamW (אלגוריתם לעדכון משקלים) ב-PyTorch הוא פונקציה ארוכה, עם לולאות, מקרי קצה וחישובים ידניים. ב-Fastai הוא **מורכב מחלקים קטנים** שכבר קיימים:

> [!example]- AdamW ב-Fastai
> ```python
> def weight_decay(p, lr, wd, do_wd=True, **kwargs):
>     "Weight decay as decaying `p` with `lr*wd`"
>     if do_wd: p.data.mul_(1 - lr*wd)
>     return p
> weight_decay.defaults = dict(wd=0.)
>
> # "A `Optimizer` for Adam with `lr`, `mom`, `sqr_mom`, `eps` and `params`"
> steppers = [] if wd==0. else [weight_decay] if decouple_wd else [l2_reg]
> steppers.append(adam_step)
> stats = [partial(average_grad, dampening=True), average_sqr_grad, step_stat]
> return Optimizer(params, steppers, stats=stats, lr=lr, mom=mom, sqr_mom=sqr_mom, eps=eps, wd=wd)
> ```
> אין צורך להבין את Adam עצמו בשלב הזה. הנקודה: אלגוריתם מסובך נבנה מצירוף של רכיבים קטנים ומודולריים.

השורה התחתונה: **Fastai נותנת יעילות, ו-PyTorch נותנת שליטה.** מתחילים ב-Fastai, ויורדים ל-PyTorch כשצריך להבין או לשנות משהו.

## 1.3 Jupyter Notebook

כל העבודה המעשית בקורס נעשית ב**מחברות Jupyter (Jupyter Notebook)**: מסמך אינטראקטיבי שמשלב קוד שרץ, טקסט, ותוצאות (טבלאות, גרפים, תמונות), כולם במקום אחד. נקודת התחלה טובה היא המחברות של ג'רמי הווארד ב-Kaggle.

- המחברת מחולקת ל**תאים (Cells)**: תאי קוד, ותאי טקסט (Markdown, כולל נוסחאות LaTeX).
- מריצים תא עם `Shift + Enter`. המספר שליד התא, `In [5]`, אומר באיזה סדר הוא רץ.
- הפלט מופיע ישירות מתחת לתא שהפיק אותו, וזה מקל מאוד על ניתוח מהיר של הדאטה.

> [!מלכודת] הזיכרון של המחברת
> המשתנים נשמרים בזיכרון משותף (Global State) לפי **הסדר שבו הרצתם את התאים**, לא לפי הסדר שלהם בדף. אם מריצים תא מאמצע המחברת בלי שהתאים שלפניו רצו, יש שגיאות של משתנים לא מוגדרים. וגרוע מזה: אם שיניתם תא מוקדם ולא הרצתם מחדש את מה שאחריו, התוצאות שאתם רואים לא תואמות את הקוד.

> [!info]- קיצורים ועזרה
> - **שני מצבים:** מצב עריכה (Edit Mode, `Enter`) ומצב פיקוד (Command Mode, `Esc`).
> - במצב פיקוד: `A` מוסיף תא מעל, `B` מוסיף תא מתחת, `D, D` מוחק תא.
> - **עזרה:** סימן שאלה לפני פונקציה (`?learner`) מציג את התיעוד שלה, ו-`doc(...)` של Fastai פותח את התיעוד המלא.
> - **שגיאות:** הודעת שגיאה בפייתון (Traceback) קוראים **מלמטה למעלה**: השורה האחרונה אומרת מה השגיאה (למשל אי-התאמה בממדים של טנזורים), ומעליה השורה המדויקת שנכשלה.

> [!אמלק] אמל"ק
> - **Top-down:** מתחילים מיישומים (Fastai), ויורדים למנגנון (טנזורים, נגזרות) ולמתמטיקה.
> - **PyTorch** = הבסיס (טנזורים, Autograd, שכבות). **Fastai** = מעטפת מעליה שמפשטת, בלי לוותר על שליטה.
> - **Jupyter:** תאים של קוד וטקסט, פלט מתחת לכל תא. להיזהר מסדר ההרצה.

## ראו גם

- [[03-fastai/11-is-it-a-bird|ציפור או לא]]: המודל הראשון ב-Fastai.
- [[05-pytorch-networks/20-the-training-recipe|מתכון האימון]]: אותה למידה, בשכבה של PyTorch.
- [[04-from-scratch/15-gradient-descent|Gradient Descent]]: השכבה הכי נמוכה, ממומשת ביד.
