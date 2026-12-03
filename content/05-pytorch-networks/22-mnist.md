---
title: "MNIST: ‏MLP מול CNN"
group: "רשתות ב-PyTorch"
topic: 5
description: "זיהוי ספרות בכתב יד: MLP שמשטח את התמונה מול רשת קונבולוציה ששומרת על המבנה שלה. 96.7% מול 98.7%, וניתוח הטעויות."
aliases: ["05-pytorch-networks/03-mnist"]
---

## 3.1 הדאטה

> [!הגדרה] MNIST
> דאטהסט של **ספרות בכתב יד**: תמונות בגווני אפור בגודל $28 \times 28$ פיקסלים, ו-**10 מחלקות** (הספרות 0 עד 9). 60,000 תמונות אימון ו-10,000 תמונות בדיקה.

```python
transform = transforms.Compose([
    transforms.ToTensor(),                  # תמונה → טנזור, ערכים בין 0 ל-1
    transforms.Normalize((0.5,), (0.5,))    # מזיז לטווח בין 1- ל-1
])
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
```

`torchvision` מוריד את הדאטהסט ומפעיל עליו טרנספורמציות, ו-`DataLoader` מחלק ל[[05-pytorch-networks/21-mini-batches|אצוות]] (469 אצוות של 128 באימון).

ההמשך הוא [[05-pytorch-networks/20-the-training-recipe|אותו מתכון]] בדיוק: `CrossEntropyLoss`, `Adam` עם `lr=0.001`, ולולאת ארבעת הצעדים. מה שמשתנה הוא **הרשת**, ושם מעניין להשוות.

## 3.2 ניסיון ראשון: MLP

```python
class MNIST_MLP(nn.Module):
    def __init__(self):
        super(MNIST_MLP, self).__init__()
        self.flatten = nn.Flatten()               # 28x28 → 784
        self.hidden1 = nn.Linear(28 * 28, 128)
        self.relu1 = nn.ReLU()
        self.hidden2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.output = nn.Linear(64, 10)           # ציון לכל ספרה
```

השכבה הראשונה, **`Flatten`**, משטחת את התמונה לווקטור של 784 מספרים, בדיוק כמו ש[[01-foundations/02-the-artificial-neuron#2.3 דוגמה: אלכסון ראשי או אלכסון משני|שיטחנו את תמונות האלכסונים]]. אחריה, MLP רגיל.

**התוצאה:** אחרי 5 epochs, **96.70%** דיוק על סט הבדיקה.

> [!מלכודת] מה מפסידים כשמשטחים
> אחרי `Flatten`, הרשת לא יודעת שפיקסל 1 ופיקסל 29 הם **שכנים** (אחד מעל השני). מבחינתה, אלה שני מספרים כלשהם ברשימה. כל ה**מבנה המרחבי** של התמונה הולך לאיבוד, וזה בדיוק [[01-foundations/05-representation#5.3 האתגר: לשמור על המבנה|האתגר של הייצוג]]: להפוך למספרים בלי לאבד את המבנה.

## 3.3 רשת קונבולוציה (CNN)

> [!הגדרה] רשת קונבולוציה (Convolutional Neural Network, CNN)
> רשת שעובדת על התמונה **כתמונה**, בלי לשטח אותה בהתחלה:
> - **שכבת קונבולוציה (`Conv2d`):** **מסנן (Filter)** קטן, כאן $3 \times 3$, שמחליק על כל התמונה ומחפש תבנית מקומית, כמו קצה או פינה. כל מסנן מייצר "מפה" של איפה בתמונה התבנית מופיעה.
> - **שכבת Pooling (`MaxPool2d`):** מקטינה את המפה פי 2 בכל ממד, ושומרת מכל ריבוע $2 \times 2$ רק את הערך הגבוה.

```mermaid
flowchart LR
    A["תמונה<br/>1×28×28"] --> B["Conv 3×3, 16 מסננים<br/>+ ReLU"]
    B --> C["MaxPool<br/>16×14×14"]
    C --> D["Conv 3×3, 32 מסננים<br/>+ ReLU"]
    D --> E["MaxPool<br/>32×7×7"]
    E --> F["שיטוח<br/>1568"]
    F --> G["Linear 1568→128<br/>+ ReLU"]
    G --> H["Linear 128→10"]
```

השיטוח קורה רק **בסוף**, אחרי שהקונבולוציות כבר הפכו את התמונה ל-32 מפות של תבניות. זו בדיוק [[01-foundations/05-representation#5.4 התרומה הגדולה של רשתות נוירונים|השכבות שלומדות ייצוג]]: השכבה הראשונה מוצאת תבניות פשוטות, והשנייה מרכיבה מהן תבניות מורכבות יותר.

> [!example]- הקוד: הרשת
> ```python
> class MNIST_CNN(nn.Module):
>     def __init__(self):
>         super(MNIST_CNN, self).__init__()
>         self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
>         self.relu1 = nn.ReLU()
>         self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
>         self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
>         self.relu2 = nn.ReLU()
>         self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
>         self.fc1 = nn.Linear(32 * 7 * 7, 128)
>         self.relu3 = nn.ReLU()
>         self.fc2 = nn.Linear(128, 10)
>
>     def forward(self, x):
>         x = self.pool1(self.relu1(self.conv1(x)))   # 1x28x28 → 16x14x14
>         x = self.pool2(self.relu2(self.conv2(x)))   # 16x14x14 → 32x7x7
>         x = x.view(x.size(0), -1)                   # שיטוח: 32*7*7 = 1568
>         x = self.relu3(self.fc1(x))
>         return self.fc2(x)
> ```
> `padding=1` מוסיף מסגרת של אפסים סביב התמונה, כדי שקונבולוציה $3\times3$ לא תקטין אותה. `x.view(x.size(0), -1)` משטח כל תמונה באצווה, ומשאיר את ממד האצווה.

**התוצאה:** אחרי **3** epochs בלבד, **98.66%** דיוק.

## 3.4 ההשוואה וניתוח הטעויות

| | MLP | CNN |
| --- | --- | --- |
| הקלט לרשת | וקטור של 784 (משוטח) | תמונה $28 \times 28$ |
| מבנה מרחבי | הולך לאיבוד | נשמר |
| Epochs | 5 | 3 |
| דיוק על הבדיקה | 96.70% | **98.66%** |
| טעויות באצווה של בדיקה | 2 מתוך 128 | 1 מתוך 64 |

כדאי תמיד **להסתכל על הטעויות**: המחברות מציגות תמונות שסווגו נכון (בירוק) ותמונות שסווגו לא נכון (באדום), עם התווית האמיתית (T) והחזויה (P). ככה רואים אילו ספרות מבלבלות את המודל, ולפעמים גם שהטעות בכלל בתווית.

רשתות קונבולוציה הן נושא שלם בהמשך הקורס.

> [!אמלק] אמל"ק
> - **MNIST:** ספרות בכתב יד, $28\times28$, 10 מחלקות. אותו מתכון אימון, רשתות שונות.
> - **MLP** משטח את התמונה (`Flatten`) ומאבד את המבנה המרחבי: 96.7%.
> - **CNN:** מסננים קטנים שמחליקים על התמונה (`Conv2d`) והקטנה (`MaxPool2d`), ושיטוח רק בסוף: 98.7%, בפחות epochs.
> - הלקח: **ייצוג ששומר על המבנה** (וארכיטקטורה שמנצלת אותו) עושה את ההבדל.

## ראו גם

- [[01-foundations/05-representation|עניין הייצוג]]: למה שמירה על המבנה חשובה.
- [[02-neural-networks/07-from-neuron-to-network#1.3 ארכיטקטורה|ארכיטקטורה]]: עוד סוגי רשתות.
- [[03-fastai/13-choosing-a-model|בחירת מודל]]: רשתות קונבולוציה גדולות ומאומנות מראש, כמו `resnet18`.
- [[05-pytorch-networks/20-the-training-recipe|מתכון האימון]]: הלולאה שמאמנת את שתי הרשתות.
