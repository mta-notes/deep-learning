---
publish: true
url: 05-pytorch-networks/19-the-training-recipe
description: "מה PyTorch עושה במקומנו: nn.Module, nn.Linear, Autograd ואופטימייזר. הכנת הדאטה, רשת MLP, ולולאת האימון בארבעה צעדים, על דאטהסט Iris."
---
# חלק 19: מתכון האימון ב-PyTorch

ב[[ד - מימוש מאפס/14 - פונקציית טעות ו-Gradient Descent|מימוש מאפס]] כתבנו הכול ביד: המשקלים, הנגזרות והעדכון. PyTorch עושה את אותו הדבר בדיוק, אבל אוטומטית, ולכל רשת, בכל גודל.

## 1.1 מה מתחלף במה

| במימוש מאפס | ב-PyTorch | מה זה |
| --- | --- | --- |
| `self._w`, `self._b` | `nn.Linear(in, out)` | שכבה שלמה: מטריצת משקלים והטיות |
| `x @ self._w + self._b` | `model(x)` | Forward |
| `mse(preds, y)` | `nn.MSELoss()`, `nn.CrossEntropyLoss()` | פונקציית הטעות |
| נוסחת `dw` שגזרנו ביד | `loss.backward()` | **[[ו - PyTorch מבפנים/23 - Autograd והגרף החישובי\|Autograd]]** מחשב את כל הנגזרות |
| `w -= lr * dw` | `optimizer.step()` | עדכון המשקלים |

## 1.2 הדאטה: Iris

**Iris** הוא דאטהסט קלאסי: 150 פרחי איריס, ולכל אחד **4 תכונות** (אורך ורוחב של עלי הגביע ועלי הכותרת). המטרה: לסווג ל-**3 סוגים**. זו בעיית [[א - יסודות/04 - רגרסיה וסיווג#4.2 סיווג (Classification)|סיווג רב-מחלקתי]].

הכנת הדאטה, בשלושה צעדים:

1. **חלוקה:** 80% אימון (120 פרחים) ו-20% בדיקה (30), עם `stratify=y`, כדי שהיחס בין שלושת הסוגים יהיה זהה בשני החלקים.
2. **נרמול (Standardization):** `StandardScaler` מביא כל תכונה לממוצע 0 וסטיית תקן 1. זה עוזר לאימון להתכנס מהר, ופותר את בעיית [[ד - מימוש מאפס/15 - רגרסיה עם נוירון אחד#2.4 דאטה אמיתי: מחירי בתים|התכונות בסדרי גודל שונים]].
3. **המרה לטנזורים:** התכונות כ-`float32`, והתוויות כ-`long` (מספרים שלמים), כי זה מה ש-`CrossEntropyLoss` מצפה לקבל.

> [!מלכודת] דליפת מידע (Data Leakage)
> את הממוצע וסטיית התקן מחשבים **רק על סט האימון** (`fit_transform`), ועל סט הבדיקה רק מפעילים אותם (`transform`). אם מחשבים אותם על כל הדאטה, מידע מסט הבדיקה "דולף" לאימון, והבדיקה כבר לא הוגנת.

> [!example]- הקוד: הכנת הדאטה
> ```python
> import torch
> import torch.nn as nn
> import torch.optim as optim
> from sklearn.datasets import load_iris
> from sklearn.model_selection import train_test_split
> from sklearn.preprocessing import StandardScaler
>
> torch.manual_seed(42)     # תוצאות זהות בכל הרצה
>
> iris = load_iris()
> X, y = iris.data, iris.target      # (150, 4), (150,)
>
> X_train, X_test, y_train, y_test = train_test_split(
>     X, y, test_size=0.2, random_state=42, stratify=y)
>
> scaler = StandardScaler()
> X_train_scaled = scaler.fit_transform(X_train)   # לומד ממוצע וסטיית תקן מהאימון בלבד
> X_test_scaled = scaler.transform(X_test)         # ומפעיל אותם על הבדיקה
>
> X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
> X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
> y_train_t = torch.tensor(y_train, dtype=torch.long)
> y_test_t = torch.tensor(y_test, dtype=torch.long)
> ```

## 1.3 הרשת: MLP

> [!הגדרה] MLP (Multi-Layer Perceptron)
> [[ב - רשתות נוירונים/07 - מנוירון לרשת|רשת Feed-Forward]] עם כמה שכבות `Linear`, ופונקציית אקטיבציה לא לינארית ביניהן.

```mermaid
flowchart LR
    A["קלט<br/>4 תכונות"] --> B["Linear 4→16<br/>+ ReLU"]
    B --> C["Linear 16→8<br/>+ ReLU"]
    C --> D["Linear 8→3"]
    D --> E["3 ציונים (logits)<br/>אחד לכל סוג"]
```

```python
class SimpleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim1, hidden_dim2, output_dim):
        super(SimpleMLP, self).__init__()
        self.hidden1 = nn.Linear(input_dim, hidden_dim1)
        self.relu1 = nn.ReLU()
        self.hidden2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.relu2 = nn.ReLU()
        self.output = nn.Linear(hidden_dim2, output_dim)

    def forward(self, x):
        x = self.relu1(self.hidden1(x))
        x = self.relu2(self.hidden2(x))
        return self.output(x)

model = SimpleMLP(input_dim=4, hidden_dim1=16, hidden_dim2=8, output_dim=3)
```

- יורשים מ-`nn.Module`, ומגדירים שני דברים: **השכבות** (ב-`__init__`) ו**איך המידע זורם** ביניהן (ב-`forward`).
- בשכבות הנסתרות יש **ReLU**, כדי שהרשת [[ב - רשתות נוירונים/08 - פונקציות אקטיבציה#2.2 למה צריך אותה?|לא תקרוס לשכבה לינארית אחת]].
- בשכבת הפלט **אין** אקטיבציה. יוצאים שלושה מספרים, **Logits**: ציון לכל סוג. הגבוה ביותר הוא התחזית.
- לרשת הזו יש [[ב - רשתות נוירונים/07 - מנוירון לרשת#1.4 בקוד|243 פרמטרים]].

## 1.4 פונקציית טעות ואופטימייזר

```python
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)
```

- **`CrossEntropyLoss` (אנטרופיה צולבת):** פונקציית הטעות המתאימה לסיווג רב-מחלקתי. היא הופכת את ה-Logits להסתברויות (Softmax) בפנים, ומענישה לפי כמה הסתברות המודל נתן לתשובה הנכונה. זו עוד [[א - יסודות/03 - מודל הלמידה#3.3 מה בעצם ממזערים?|דרך למדוד מרחק]], שמתאימה לסיווג יותר מ-MSE.
- **`Adam`:** אופטימייזר, גרסה משופרת של [[ד - מימוש מאפס/14 - פונקציית טעות ו-Gradient Descent|Gradient Descent]], שמתאים את גודל הצעד לכל משקל בנפרד. מקבל את כל המשקלים של המודל (`model.parameters()`) ואת קצב הלמידה.

## 1.5 לולאת האימון: ארבעה צעדים

זה הלב של כל אימון ב-PyTorch, ותראו אותו שוב ושוב:

```mermaid
flowchart LR
    Z["1\. zero_grad<br/>איפוס נגזרות"] --> F["2\. Forward<br/>predictions = model(X)"]
    F --> L["3\. Loss + Backward<br/>loss.backward()"]
    L --> S["4\. Step<br/>optimizer.step()"]
    S -->|"epoch הבא"| Z
```

```python
for epoch in range(1, epochs + 1):
    model.train()
    optimizer.zero_grad()                       # 1. מאפסים נגזרות קודמות
    predictions = model(X_train_t)              # 2. Forward
    loss = criterion(predictions, y_train_t)    # 3. Loss
    loss.backward()                             #    ו-Backward: Autograd מחשב את כל הנגזרות
    optimizer.step()                            # 4. עדכון המשקלים

    model.eval()
    with torch.no_grad():                       # בדיקה, בלי לחשב נגזרות
        test_preds = model(X_test_t)
        predicted_classes = torch.argmax(test_preds, dim=1)
        accuracy = (predicted_classes == y_test_t).float().mean().item()
```

> [!מלכודת] למה `zero_grad`
> ב-PyTorch, `backward()` **מוסיף** את הנגזרות החדשות לאלה שכבר שמורות, ולא מחליף אותן. בלי איפוס בתחילת כל צעד, הנגזרות מצטברות מצעד לצעד, והעדכונים יוצאים שגויים.

> [!info]- `train()`, `eval()` ו-`no_grad()`
> - `model.train()` ו-`model.eval()` מחליפים את מצב הרשת. ברשת הזו אין הבדל, אבל יש שכבות (כמו Dropout ו-BatchNorm) שמתנהגות אחרת באימון ובבדיקה, ולכן זה הרגל טוב.
> - `torch.no_grad()` אומר ל-PyTorch לא לעקוב אחרי הפעולות לצורך גזירה. בבדיקה לא מעדכנים משקלים, אז זה חוסך זיכרון וזמן.
> - `torch.argmax(test_preds, dim=1)` בוחר, לכל פרח, את הסוג עם הציון הגבוה ביותר.

## 1.6 התוצאה

200 epochs:

| Epoch | Loss | דיוק על סט הבדיקה |
| --- | --- | --- |
| 1 | 1.0960 | 33.33% (ניחוש, אחד משלושה) |
| 20 | 0.4414 | 80.00% |
| 40 | 0.1475 | 93.33% |
| 80 | 0.0402 | 96.67% |
| 200 | 0.0292 | 96.67% |

הטעות יורדת כל הזמן, והדיוק על 30 הפרחים שהמודל לא ראה מתייצב על 96.67%: 29 מתוך 30.

> [!אמלק] אמל"ק
> - **PyTorch מחליף את העבודה הידנית:** `nn.Linear` (משקלים), `loss.backward()` (נגזרות, עם Autograd), `optimizer.step()` (עדכון).
> - **הכנת הדאטה:** חלוקה עם `stratify`, נרמול עם `StandardScaler` (מחושב **רק על האימון**), טנזורים.
> - **הרשת:** `nn.Module` עם `__init__` (שכבות) ו-`forward` (הזרימה). ReLU בנסתרות, Logits בפלט.
> - **הטעות והאופטימייזר:** `CrossEntropyLoss` לסיווג, `Adam`.
> - **הלולאה:** `zero_grad` ← Forward ← Loss + `backward` ← `step`. בדיקה עם `eval()` ו-`no_grad()`.

## ראו גם

- [[ד - מימוש מאפס/17 - סיווג בינארי עם נוירון אחד|סיווג בינארי מאפס]]: אותו דבר, עם נגזרות ביד.
- [[ה - רשתות ב-PyTorch/20 - Mini-batches ורגרסיה|Mini-batches]]: אותו מתכון, עם אצוות ורגרסיה.
- [[ה - רשתות ב-PyTorch/21 - MNIST — MLP מול CNN|MNIST]]: אותו מתכון, על תמונות.
- [[ג - Fastai/10 - Fastai, PyTorch ו-Jupyter|Fastai ו-PyTorch]]: מה Fastai מסתירה מעל השכבה הזו.
- [[ו - PyTorch מבפנים/22 - טנזורים|PyTorch מבפנים]]: מה עומד מאחורי כל שורה במתכון, מהטנזורים ועד שמירת המודל.
