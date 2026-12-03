---
title: "Mini-batches ורגרסיה"
group: "רשתות ב-PyTorch"
topic: 5
description: "אותו מתכון, לבעיית רגרסיה: מחירי בתים בקליפורניה עם רשת שלמה, MSELoss, ואימון באצוות קטנות (Mini-batches) עם DataLoader."
aliases: ["05-pytorch-networks/02-mini-batches"]
---

אותו [[05-pytorch-networks/20-the-training-recipe|מתכון אימון]], עם שני שינויים: הבעיה היא **רגרסיה** ולא סיווג, והאימון נעשה ב**אצוות קטנות**.

## 2.1 רגרסיה עם רשת

הדאטהסט הוא **California Housing**, אותו אחד ש[[04-from-scratch/16-linear-regression#2.4 דאטה אמיתי: מחירי בתים|מימשנו מאפס עם נוירון אחד]]: 8 תכונות, ומחיר בית חציוני לחזות. הפעם, עם רשת שלמה:

```python
class CaliforniaHousingFFNN(nn.Module):
    def __init__(self, input_dim):
        super(CaliforniaHousingFFNN, self).__init__()
        self.hidden1 = nn.Linear(input_dim, 64)
        self.relu1 = nn.ReLU()
        self.hidden2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.output = nn.Linear(32, 1)        # נוירון פלט אחד: המחיר

    def forward(self, x):
        x = self.relu1(self.hidden1(x))
        x = self.relu2(self.hidden2(x))
        return self.output(x)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
```

מה ההבדלים מסיווג?

| | סיווג (Iris) | רגרסיה (California Housing) |
| --- | --- | --- |
| שכבת הפלט | נוירון לכל מחלקה (3) | **נוירון אחד**: מספר ממשי |
| אקטיבציה בפלט | אין (Logits) | אין: המחיר יכול להיות כל מספר |
| פונקציית הטעות | `CrossEntropyLoss` | **`MSELoss`** |
| התוויות | `long` (מחלקה) | `float32` (מספר) |

וגם ההבדל מהמימוש מאפס: בזכות **נרמול** התכונות (`StandardScaler`), קצב הלמידה הוא 0.001 ולא $10^{-7}$.

## 2.2 Mini-batches

עד עכשיו, בכל צעד של האימון העברנו ברשת **את כל הדאטה בבת אחת**, וחישבנו ממנו נגזרת אחת. כאן מחלקים את הדאטה ל**אצוות קטנות**:

> [!הגדרה] אצווה (Batch, Mini-batch)
> קבוצה קטנה של דוגמאות (כאן 64) שעוברות ברשת יחד. על כל אצווה מחשבים טעות, נגזרות, ו**מעדכנים את המשקלים**. Epoch אחד = מעבר על כל האצוות.

```python
train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)

for epoch in range(1, epochs + 1):
    model.train()
    for batch_X, batch_y in train_loader:     # לולאה פנימית: אצווה אחרי אצווה
        optimizer.zero_grad()
        predictions = model(batch_X)
        loss = criterion(predictions, batch_y)
        loss.backward()
        optimizer.step()
```

- **`TensorDataset`** מצמיד כל קלט לתווית שלו.
- **`DataLoader`** מחלק לאצוות, ו-`shuffle=True` מערבב את הסדר מחדש בכל Epoch.

למה זה עדיף?

1. **זיכרון:** דאטהסט אמיתי (מיליוני תמונות) לא נכנס לזיכרון בבת אחת.
2. **יותר עדכונים:** 16,512 דוגמאות באצוות של 64 הן 258 עדכונים בכל Epoch, במקום עדכון אחד.
3. זה בדיוק "בחר דוגמה (או קבוצה) אקראית" של [[01-foundations/03-the-learning-model#3.4 איך האלגוריתם מחפש|אלגוריתם הלמידה]]. כל אצווה נותנת הערכה קצת רועשת של הגרדיאנט האמיתי, וזה מספיק כדי להתקדם בכיוון הנכון.

גם ב-Fastai יש את אותו הדבר: ה-`DataLoaders` של [[03-fastai/12-datablock|DataBlock]] מקבצים לאצוות.

## 2.3 התוצאה

25 epochs. בכל אחד מודדים גם את הטעות על **סט הבדיקה** (4,128 בתים שהמודל לא ראה):

| Epoch | Train MSE | Test MSE |
| --- | --- | --- |
| 1 | 1.5014 | 0.6078 |
| 5 | 0.3709 | 0.3731 |
| 10 | 0.3236 | 0.3352 |
| 20 | 0.2901 | 0.2997 |
| 25 | 0.2809 | 0.3120 |

שימו לב לשורה האחרונה: טעות האימון **ממשיכה לרדת**, אבל טעות הבדיקה **עלתה** קצת. זה הסימן הראשון ל[[01-foundations/06-data-and-generalization#6.3 מרחב ההיפותזות: פשוט מדי או מסובך מדי|Overfitting]], ובדיוק בשביל זה [[04-from-scratch/17-hyperparameters#3.4 אימון מול בדיקה (Training vs. Testing)|עוקבים אחרי שתיהן]].

**חזוי מול אמיתי:** גרף פיזור שבו כל נקודה היא בית, ציר אחד המחיר האמיתי והשני החזוי. מודל מושלם היה שם את כל הנקודות על הקו $y = x$. ככל שהענן צמוד יותר לקו, המודל טוב יותר.

> [!אמלק] אמל"ק
> - **רגרסיה ברשת:** נוירון פלט אחד, בלי אקטיבציה, `MSELoss`. נרמול מאפשר קצב למידה סביר.
> - **Mini-batch:** מעדכנים משקלים אחרי כל אצווה קטנה, לא אחרי כל הדאטה. `DataLoader(batch_size=64, shuffle=True)`.
> - יתרונות: זיכרון, הרבה יותר עדכונים בכל Epoch.
> - **מעקב אחרי Train ו-Test:** כשהבדיקה מפסיקה להשתפר והאימון ממשיך, מתחיל Overfitting.

## ראו גם

- [[04-from-scratch/16-linear-regression|רגרסיה עם נוירון אחד]]: אותו דאטהסט, מאפס.
- [[05-pytorch-networks/20-the-training-recipe|מתכון האימון]]: הלולאה הבסיסית.
- [[05-pytorch-networks/22-mnist|MNIST]]: אצוות של תמונות.
- [[04-from-scratch/19-vectorization|וקטוריזציה]]: למה מעבירים אצווה שלמה בבת אחת.
