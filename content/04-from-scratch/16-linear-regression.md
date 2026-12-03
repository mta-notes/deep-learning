---
title: "רגרסיה עם נוירון אחד"
group: "מימוש מאפס"
topic: 4
description: "מימוש מלא מאפס: דאטה סינתטי, נוירון אחד בלי אקטיבציה, אימון עם Gradient Descent, ואחר כך דאטה אמיתי של מחירי בתים עם 8 תכונות."
aliases: ["04-from-scratch/02-linear-regression"]
---

כל ששת המרכיבים של [[01-foundations/03-the-learning-model|מודל הלמידה]], בקוד, על הבעיה הכי פשוטה שיש: [[01-foundations/04-regression-and-classification#4.1 רגרסיה (Regression)|רגרסיה לינארית]] עם נוירון אחד.

| מרכיב | כאן |
| --- | --- |
| דאטה | 20 נקודות $(x, y)$ |
| משפחת היפותזות | כל הישרים $wx + b$: נוירון אחד, בלי פונקציית אקטיבציה |
| פונקציית טעות | MSE |
| אלגוריתם | [[04-from-scratch/15-gradient-descent\|Gradient Descent]] |

## 2.1 הדאטה

מייצרים דאטה **סינתטי**: 20 נקודות בטווח $[-2, 2]$, סביב הישר $y = 1.5x + 2$, עם קצת רעש אקראי.

```python
x = torch.linspace(-2, 2, steps=20)[:, None]
y = 1.5 * x + 2.0 + torch.randn_like(x) * 0.15
```

כאן, ורק כאן, אנחנו **יודעים** מה הפונקציה החבויה ($1.5x + 2$), כי המצאנו אותה. זה מאפשר לבדוק אם הלמידה מצליחה למצוא אותה מתוך הנקודות בלבד.

## 2.2 הרשת: משפחת ההיפותזות

```python
class NetRegression1D:
    def __init__(self):
        self._w = torch.randn(1)     # משקל אקראי
        self._b = torch.randn(1)     # הטיה אקראית

    def forward(self, x):
        return self._w * x + self._b
```

נוירון אחד: משקל אחד, הטיה אחת, ופונקציית אקטיבציה שהיא הזהות. המשקלים מאותחלים **אקראית** (מהתפלגות נורמלית): $w = 0.3367$, $b = 0.1288$. זה שלב 1 של [[01-foundations/03-the-learning-model#3.4 איך האלגוריתם מחפש|אלגוריתם הלמידה]].

> [!info]- בדיקה ידנית של הרשת
> אם מציבים ביד $w = 5$, $b = -2$ ומעבירים $x = 2$, יוצא $5 \cdot 2 - 2 = 8$. כלומר, המשקלים קובעים לגמרי את ההתנהגות: זה [[01-foundations/02-the-artificial-neuron#2.4 נוירון הוא סוג של תכנית מחשב|"הקוד" של הנוירון]].

## 2.3 האימון והתוצאה

מריצים את [[04-from-scratch/15-gradient-descent#1.4 לולאת האימון|לולאת האימון]] 500 epochs, עם קצב למידה $\text{lr} = 0.01$:

> [!example]- הקוד המלא
> ```python
> def mse(preds, acts):
>     return ((preds - acts) ** 2).mean()
>
> n = NetRegression1D()
> epochs = 500
> lr = 0.01
> Loss = []
>
> for _ in range(epochs):
>     preds = n.forward(x)
>     loss = mse(preds, y)
>     Loss.append(loss.item())
>
>     # חישוב נגזרות ידני
>     dw = (-2 / x.shape[0]) * (torch.sum(x * (y - preds)))
>     db = (-2 / x.shape[0]) * (torch.sum(y - preds))
>
>     # עדכון משקולות
>     n._w -= lr * dw
>     n._b -= lr * db
> ```

**התוצאה:**

- **עקומת הטעות (Loss Curve)** יורדת בתלילות בהתחלה, ואז מתייצבת סביב ערך מינימלי.
- **הישר שנלמד** קרוב לישר האמיתי, אבל לא זהה לו: במחברת יצא $w \approx 1.27$, $b \approx 2.22$, לעומת $1.5$ ו-$2$ האמיתיים.

למה לא בדיוק? כי הלמידה לא רואה את $1.5x + 2$. היא רואה רק **20 נקודות רועשות**, וממזערת את הטעות עליהן ([[01-foundations/03-the-learning-model#3.3 מה בעצם ממזערים?|זה הקירוב שדיברנו עליו]]).

## 2.4 דאטה אמיתי: מחירי בתים

**California Housing** (מתוך Scikit-Learn): 20,640 שכונות בקליפורניה, ולכל אחת **8 תכונות**: הכנסה חציונית (`MedInc`), גיל הבתים (`HouseAge`), מספר חדרים ממוצע (`AveRooms`), חדרי שינה (`AveBedrms`), אוכלוסייה (`Population`), תפוסה ממוצעת (`AveOccup`), קו רוחב וקו אורך. המטרה: לחזות את **מחיר הבית החציוני**.

עכשיו יש 8 קלטים, אז הנוירון צריך 8 משקלים: זו [[01-foundations/04-regression-and-classification#4.1 רגרסיה (Regression)|רגרסיה מולטי-לינארית]]. במקום לכתוב $w_1x_1 + \dots + w_8x_8$ לכל דוגמה, כותבים את כל הדאטה כ**מטריצה** וכופלים פעם אחת:

$$\hat{Y} = X \cdot W + b$$

כאשר $X$ היא מטריצה בגודל $20640 \times 8$ (שורה לכל שכונה) ו-$W$ היא וקטור עמודה $8 \times 1$. גם הגרדיאנט נכתב כמכפלת מטריצות:

$$\frac{\partial L}{\partial W} = \frac{-2}{N}(Y - \hat{Y})\,X$$

למה זה עדיף על לולאה, ב[[04-from-scratch/19-vectorization|וקטוריזציה]].

> [!example]- הקוד: רגרסיה עם 8 תכונות
> ```python
> data = fetch_california_housing()
> X = torch.tensor(data.data, dtype=torch.float64)                   # (20640, 8)
> Y = torch.tensor(data.target, dtype=torch.float64).reshape(1, -1)  # (1, 20640)
>
> class NetRegressionMulti:
>     def __init__(self, inputs_num):
>         self._w = torch.rand((inputs_num, 1), dtype=torch.float64)
>         self._b = torch.rand(1, dtype=torch.float64)
>
>     def forward(self, x):
>         return torch.transpose(x @ self._w, 0, 1) + self._b
>
> n_housing = NetRegressionMulti(X.shape[1])
> epochs = 100
> lr = 0.0000001
>
> for _ in range(epochs):
>     preds = n_housing.forward(X)
>     loss = mse(preds, Y)
>     dw = (-2 / X.shape[0]) * (Y - preds) @ X
>     db = (-2 / X.shape[0]) * (torch.sum(Y - preds))
>     n_housing._w -= lr * dw.view(n_housing._w.shape)
>     n_housing._b -= lr * db
> ```
> - `float64` (במקום ברירת המחדל `float32`) בשביל דיוק מספרי בחישובי המטריצות.
> - `transpose` הופך את התוצאה לשורה, כדי שתתאים לצורה של `Y`. ו-`dw.view(...)` מחזיר את הגרדיאנט לצורה של `_w`. כל ההתעסקות הזו בצורות היא בדיוק [[04-from-scratch/19-vectorization#5.4 מלכודת: וקטורים חד-ממדיים|הנושא של וקטוריזציה]].

> [!מלכודת] קצב הלמידה הזעיר
> כדי שהאימון לא יתפוצץ, היה צריך קצב למידה של $10^{-7}$. הסיבה: התכונות בסדרי גודל שונים מאוד (`Population` באלפים, `AveRooms` סביב 5), ולכן גם הנגזרות. הפתרון המקובל הוא **לנרמל** את התכונות לפני האימון, כמו שעושים ב[[05-pytorch-networks/21-mini-batches|גרסת ה-PyTorch]] של אותה בעיה. מה קורה עם קצבי למידה אחרים, ב[[04-from-scratch/17-hyperparameters|מה משפיע על התוצאה]].

> [!אמלק] אמל"ק
> - **רגרסיה עם נוירון אחד** = $wx + b$, משקלים אקראיים בהתחלה, MSE, ו-Gradient Descent עם נגזרות שחישבנו ביד.
> - על דאטה סינתטי הלמידה מתקרבת לישר האמיתי, אבל לא בדיוק: היא רואה רק נקודות רועשות.
> - **עם הרבה תכונות:** $\hat{Y} = XW + b$, הכול כמכפלות מטריצות.
> - תכונות בסדרי גודל שונים מכריחות קצב למידה זעיר. הפתרון: נרמול.

## ראו גם

- [[04-from-scratch/15-gradient-descent|Gradient Descent]]: מאיפה הנגזרות.
- [[04-from-scratch/17-hyperparameters|מה משפיע על התוצאה]]: אותו מודל, עם קצבי למידה ומספרי epochs שונים.
- [[05-pytorch-networks/21-mini-batches|Mini-batches ורגרסיה]]: אותו דאטהסט, עם רשת שלמה ב-PyTorch.
- [[01-foundations/04-regression-and-classification|רגרסיה וסיווג]]: רגרסיה, כמושג.
