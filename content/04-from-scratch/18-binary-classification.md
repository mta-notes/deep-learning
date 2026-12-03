---
title: "סיווג בינארי עם נוירון אחד"
group: "מימוש מאפס"
topic: 4
description: "סיווג מאפס: למה צריך סיגמואיד, הרשת, הגרדיאנט עם כלל השרשרת, בדיקה מול Autograd של PyTorch, ובחינת התוצאה עם דיוק ומטריצת בלבול."
aliases: ["04-from-scratch/04-binary-classification"]
---

עד עכשיו חזינו מספר. עכשיו רוצים **מחלקה**: 0 או 1. עדיין עם נוירון אחד, ועדיין עם [[01-foundations/03-the-learning-model|אותו מודל למידה]], רק ש-$Y = \{0, 1\}$.

## 4.1 איזו משפחת היפותזות?

האם מה שהיה לנו עד עכשיו מתאים?

$$w_1x_1 + w_2x_2 + \dots + w_nx_n + b = \sum_i w_ix_i + b = w^Tx + b$$

**לא.** הצירוף הלינארי מחזיר כל מספר ממשי, מ-$-\infty$ עד $\infty$, ואנחנו צריכים 0 או 1. צריך [[02-neural-networks/08-activation-functions|פונקציית אקטיבציה]] $\theta(w^Tx + b)$.

- **פונקציית המדרגה** $\text{sign}(w^Tx)$ מחזירה בדיוק החלטה, אבל [[02-neural-networks/08-activation-functions#2.3 פונקציית המדרגה, ולמה היא לא טובה|הנגזרת שלה 0]], ולכן [[04-from-scratch/15-gradient-descent|Gradient Descent]] לא יכול לעבוד איתה.
- **הסיגמואיד** $\sigma(w^Tx + b)$ מחזירה מספר בין 0 ל-1 (הסתברות), והיא גזירה. זו בדיוק [[01-foundations/04-regression-and-classification#4.3 רגרסיה לוגיסטית (Logistic Regression)|רגרסיה לוגיסטית]].

## 4.2 הרשת

```python
class NetClassification:
    def __init__(self, inputs_num):
        self._w = torch.rand((inputs_num, 1), dtype=torch.float64)
        self._b = torch.rand(1, dtype=torch.float64)

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + torch.exp(-x))

    def linear(self, x):
        x = x.type(self._w.type())       # שיהיה מאותו טיפוס כמו המשקלים
        return (x @ self._w) + self._b

    def forward(self, x):
        return self.sigmoid(self.linear(x))
```

שני שלבים: `linear` מחשב $z = Xw + b$, ו-`forward` מעביר אותו דרך הסיגמואיד.

> [!info]- מה הסיגמואיד עושה למספרים
> עם משקלים אקראיים קטנים:
>
> | קלט | `linear` | `forward` |
> | --- | --- | --- |
> | `[1, 2, 3]` | 0.6073 | 0.6473 |
> | `[4, 5, 6]` | 1.3413 | 0.7927 |
> | `[10, 20, 30]` | 5.5999 | 0.9963 |
> | `[40, 50, 60]` | 12.9394 | 1.0000 |
>
> ככל שהצירוף הלינארי גדל, הפלט נצמד ל-1 (**רוויה**, Saturation). זה גם אומר שהנגזרת שם כמעט 0, כי $\sigma(1-\sigma) \approx 1 \cdot 0$.

## 4.3 הדאטה ופונקציית הטעות

**הדאטה:** שני אשכולות (Clusters) של 50 נקודות במישור. אשכול אחד מקבל תווית 1 והשני תווית 0.

**פונקציית הטעות:** עדיין [[04-from-scratch/15-gradient-descent#1.1 פונקציית הטעות: MSE|MSE]], בין ההסתברות שהרשת נתנה לתווית (0 או 1). בהמשך, ב-PyTorch, נעבור ל-Cross-Entropy, שמתאימה יותר לסיווג.

## 4.4 בחינת התוצאה: דיוק ומטריצת בלבול

לפני שמאמנים, כדאי לדעת איך מודדים. כדי להפוך הסתברות להחלטה, משתמשים ב**סף (Threshold)** של 0.5:

```python
def accuracy(X, Y, n):
    preds = n.forward(X)
    preds = (preds > 0.5).float()
    return (preds == Y).float().mean()
```

> [!הגדרה] דיוק ומטריצת בלבול
> - **דיוק (Accuracy):** אחוז הדוגמאות שסווגו נכון.
> - **מטריצת בלבול (Confusion Matrix):** טבלה שבה כל שורה היא המחלקה האמיתית וכל עמודה היא המחלקה שהמודל חזה. באלכסון: הצלחות. מחוץ לאלכסון: טעויות, ואיזה סוג.
>
> | | חזה 0 | חזה 1 |
> | --- | --- | --- |
> | **באמת 0** | True Negative (TN) | False Positive (FP) |
> | **באמת 1** | False Negative (FN) | True Positive (TP) |

**קו ההפרדה (Separating Line)** הוא המקום שבו $w^Tx + b = 0$, כלומר $\sigma = 0.5$. מצד אחד שלו המודל אומר 1, ומהצד השני 0.

## 4.5 חישוב הגרדיאנט

הפעם התחזית היא $\hat{y} = \sigma(z)$, כאשר $z = w^Tx + b$. כדי לגזור את הטעות לפי $w$, משתמשים ב**כלל השרשרת (Chain Rule)**: גוזרים שלב אחרי שלב, וכופלים.

$$\frac{\partial L}{\partial w} = \frac{2}{N}\sum_i \underbrace{(\hat{y}_i - y_i)}_{\text{הטעות}} \cdot \underbrace{\hat{y}_i(1 - \hat{y}_i)}_{\sigma'(z_i)} \cdot x_i$$

כאן מנצלים את [[02-neural-networks/08-activation-functions#2.4 הסיגמואיד|התכונה הנוחה של הסיגמואיד]], $\sigma' = \sigma(1 - \sigma)$: את $\hat{y}_i$ כבר חישבנו בדרך קדימה, אז הנגזרת לא דורשת שום חישוב חדש.

> [!example]- הקוד: הגרדיאנט הידני
> ```python
> def gradient(X, Y, preds, n):
>     # preds: (1, 100), Y: (1, 100), X: (100, 2)
>     error = preds.detach() - Y.detach()
>     sigmoid_grad = preds.detach() * (1 - preds.detach())
>     dy = error * sigmoid_grad                    # (1, 100)
>
>     dw = (2 / X.shape[0]) * (X.T @ dy.T)          # (2, 1)
>     db = (2 / X.shape[0]) * torch.sum(dy)         # (1)
>     return dw, db
> ```

**איך יודעים שהנגזרת נכונה?** בודקים אותה מול **Autograd**, המנגנון של PyTorch שמחשב נגזרות **אוטומטית**: מסמנים את המשקלים ב-`requires_grad`, מחשבים את הטעות, וקוראים ל-`loss.backward()`. PyTorch עוקב אחרי כל פעולה שנעשתה, ומפעיל את כלל השרשרת בעצמו.

> [!example]- הקוד: הבדיקה מול Autograd
> ```python
> def gradient_using_pytorch(X, Y, n):
>     w_test = n._w.clone().detach().requires_grad_()
>     b_test = n._b.clone().detach().requires_grad_()
>
>     preds = 1 / (1 + torch.exp(-1 * (X @ w_test + b_test)))
>     loss = mse(preds.T, Y)
>     loss.backward()                  # PyTorch מחשב את כל הנגזרות
>     return w_test.grad, b_test.grad
> ```
> התוצאה במחברת: הגרדיאנט הידני `[0.6188, 0.4821]` והגרדיאנט של Autograd `[0.6188, 0.4821]`. **זהים.**

מכאן והלאה, ב[[05-pytorch-networks/20-the-training-recipe|PyTorch]], כבר לא נחשב נגזרות ביד: `loss.backward()` יעשה את זה בשבילנו, לכל רשת.

## 4.6 האימון והתוצאה

100 epochs, קצב למידה $0.0073$.

> [!example]- הקוד: לולאת האימון
> ```python
> n_cls = NetClassification(X_cls.shape[1])
> epochs = 100
> lr = 0.0073
>
> for _ in range(epochs):
>     preds = n_cls.forward(X_cls).T.detach()
>     loss = mse(preds, Y_cls)
>     dw, db = gradient(X_cls, Y_cls, preds, n_cls)
>     n_cls._w -= lr * dw.view(n_cls._w.shape)
>     n_cls._b -= lr * db
> ```
>
> > [!מלכודת] `dw.mean()`
> > במחברת של הקורס העדכון כתוב `n_cls._w -= lr * dw.mean()`. זה מעדכן את **שני המשקלים באותו ערך** (הממוצע של שתי הנגזרות), במקום כל משקל לפי הנגזרת שלו. בשקפים העדכון הוא `dw.view(n._w.shape)`, כמו כאן, וזה העדכון הנכון.

- **באמצע הדרך**, קו ההפרדה עדיין עובר בתוך אחד האשכולות. מטריצת הבלבול באותו רגע: כל 50 הנקודות של מחלקה 0 סווגו כ-1, ומתוך מחלקה 1, 14 סווגו כ-0 ו-36 נכון.
- **בסוף**, הקו עובר בין שני האשכולות, ומטריצת הבלבול מושלמת: 50 ו-50 באלכסון, 0 מחוצה לו. דיוק של 100%.

> [!אמלק] אמל"ק
> - לסיווג צריך פלט בין 0 ל-1: **סיגמואיד** על הצירוף הלינארי (לא $\text{sign}$, שהנגזרת שלה 0).
> - **הגרדיאנט** מחושב עם **כלל השרשרת**, ו-$\sigma' = \sigma(1-\sigma)$ הופך אותו לזול.
> - **Autograd** של PyTorch מחשב את אותו גרדיאנט אוטומטית (`loss.backward()`), וזה מה שנשתמש בו מעכשיו.
> - **הערכה:** סף 0.5, **דיוק**, **מטריצת בלבול** (TP, TN, FP, FN), וקו ההפרדה $w^Tx + b = 0$.

## ראו גם

- [[02-neural-networks/08-activation-functions|פונקציות אקטיבציה]]: הסיגמואיד והנגזרת שלה.
- [[01-foundations/04-regression-and-classification#4.3 רגרסיה לוגיסטית (Logistic Regression)|רגרסיה לוגיסטית]]: אותו מודל, כמושג.
- [[05-pytorch-networks/20-the-training-recipe|מתכון האימון]]: סיווג עם רשת שלמה ו-Autograd.
- [[04-from-scratch/19-vectorization|וקטוריזציה]]: למה כל החישובים כתובים כמכפלות מטריצות.
