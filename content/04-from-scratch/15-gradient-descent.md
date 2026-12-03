---
title: "פונקציית טעות ו-Gradient Descent"
group: "מימוש מאפס"
topic: 4
description: "איך האלגוריתם יודע לאן לזוז: פונקציית הטעות MSE, הרעיון של Gradient Descent, הנגזרות של נוירון אחד, ולולאת האימון."
aliases: ["04-from-scratch/01-gradient-descent"]
---

עד עכשיו השתמשנו בספריות. מכאן יורדים שכבה ([[03-fastai/10-fastai-and-pytorch#1.1 מלמעלה למטה (Top-down)|Top-down]]), ומממשים את הלמידה בעצמנו, עם טנזורים של PyTorch בלבד.

> [!פלשבק] פלשבק: מודל הלמידה
> כדי ללמוד צריך [[01-foundations/03-the-learning-model|ארבעה דברים]]: דאטה, משפחת היפותזות, **פונקציית טעות**, ו**אלגוריתם** שממזער אותה. העמוד הזה עוסק בשני האחרונים.

## 1.1 פונקציית הטעות: MSE

> [!הגדרה] שגיאה ריבועית ממוצעת (Mean Squared Error, MSE)
> $$\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$
> כאשר $\hat{y}_i$ היא התחזית של המודל, ו-$y_i$ התשובה הנכונה.

```python
def mse(preds, acts):
    return ((preds - acts) ** 2).mean()
```

למה בריבוע? כך הטעות תמיד חיובית (טעות למעלה וטעות למטה לא מקזזות זו את זו), וטעויות גדולות נענשות הרבה יותר מטעויות קטנות.

זו דרך אחת **למדוד מרחק בין פונקציות**, רק בנקודות הדאטה. כמו שראינו ב[[01-foundations/03-the-learning-model#3.3 מה בעצם ממזערים?|מודל הלמידה]], זה קירוב: אין לנו את הפונקציה החבויה, רק דוגמאות שלה.

## 1.2 הרעיון של Gradient Descent

יש לנו פונקציית טעות $L$, שתלויה במשקלים. רוצים למצוא משקלים שבהם היא מינימלית. איך?

> [!אלגוריתם] Gradient Descent (ירידה במורד הגרדיאנט)
> **גוזרים את פונקציית הטעות בנקודה הספציפית שבה נמצאים, והולכים בכיוון ההפוך לנגזרת.**
> $$w \leftarrow w - \text{lr} \cdot \frac{\partial L}{\partial w}$$
> חוזרים על זה שוב ושוב, עד שהטעות מפסיקה לרדת.

הרעיון הוא **לרדת**. הנגזרת אומרת לאן הטעות עולה, אז הולכים לצד השני:

- **אם הנגזרת חיובית**, הגדלה של $w$ מגדילה את הטעות. אז **מקטינים** את $w$.
- **אם הנגזרת שלילית**, הגדלה של $w$ מקטינה את הטעות. אז **מגדילים** את $w$.
- **אם הנגזרת אפס**, הגענו לנקודה שטוחה: לרוב, מינימום.

<figure class="dl-fig"><svg viewBox="0 0 600 260" width="600" role="img" aria-label="gradient descent steps on a parabola" xmlns="http://www.w3.org/2000/svg" font-family="inherit"><defs><marker id="gdarrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--secondary)"/></marker></defs><line x1="30" y1="245.0" x2="590" y2="245.0" style="stroke:currentColor;opacity:.45" stroke-width="1"/><line x1="30.0" y1="15" x2="30.0" y2="245" style="stroke:currentColor;opacity:.45" stroke-width="1"/><text x="588" y="239.0" text-anchor="end" font-size="12" fill="currentColor" direction="ltr">w</text><text x="36.0" y="27" font-size="12" fill="currentColor" direction="ltr">Loss</text><path d="M30.0,15.0 L32.8,19.3 L35.6,23.6 L38.4,27.9 L41.3,32.1 L44.1,36.2 L46.9,40.3 L49.7,44.4 L52.5,48.4 L55.3,52.4 L58.1,56.3 L61.0,60.2 L63.8,64.1 L66.6,67.9 L69.4,71.6 L72.2,75.3 L75.0,79.0 L77.8,82.7 L80.7,86.2 L83.5,89.8 L86.3,93.3 L89.1,96.7 L91.9,100.1 L94.7,103.5 L97.5,106.8 L100.4,110.1 L103.2,113.3 L106.0,116.5 L108.8,119.7 L111.6,122.8 L114.4,125.9 L117.2,128.9 L120.1,131.8 L122.9,134.8 L125.7,137.7 L128.5,140.5 L131.3,143.3 L134.1,146.1 L136.9,148.8 L139.7,151.4 L142.6,154.1 L145.4,156.6 L148.2,159.2 L151.0,161.7 L153.8,164.1 L156.6,166.5 L159.4,168.9 L162.3,171.2 L165.1,173.5 L167.9,175.7 L170.7,177.9 L173.5,180.0 L176.3,182.1 L179.1,184.2 L182.0,186.2 L184.8,188.2 L187.6,190.1 L190.4,192.0 L193.2,193.8 L196.0,195.6 L198.8,197.4 L201.7,199.1 L204.5,200.7 L207.3,202.3 L210.1,203.9 L212.9,205.4 L215.7,206.9 L218.5,208.4 L221.4,209.8 L224.2,211.1 L227.0,212.4 L229.8,213.7 L232.6,214.9 L235.4,216.1 L238.2,217.3 L241.1,218.3 L243.9,219.4 L246.7,220.4 L249.5,221.4 L252.3,222.3 L255.1,223.2 L257.9,224.0 L260.8,224.8 L263.6,225.5 L266.4,226.2 L269.2,226.9 L272.0,227.5 L274.8,228.1 L277.6,228.6 L280.5,229.1 L283.3,229.5 L286.1,229.9 L288.9,230.2 L291.7,230.5 L294.5,230.8 L297.3,231.0 L300.2,231.2 L303.0,231.3 L305.8,231.4 L308.6,231.5 L311.4,231.5 L314.2,231.4 L317.0,231.3 L319.8,231.2 L322.7,231.0 L325.5,230.8 L328.3,230.5 L331.1,230.2 L333.9,229.9 L336.7,229.5 L339.5,229.1 L342.4,228.6 L345.2,228.1 L348.0,227.5 L350.8,226.9 L353.6,226.2 L356.4,225.5 L359.2,224.8 L362.1,224.0 L364.9,223.2 L367.7,222.3 L370.5,221.4 L373.3,220.4 L376.1,219.4 L378.9,218.3 L381.8,217.3 L384.6,216.1 L387.4,214.9 L390.2,213.7 L393.0,212.4 L395.8,211.1 L398.6,209.8 L401.5,208.4 L404.3,206.9 L407.1,205.4 L409.9,203.9 L412.7,202.3 L415.5,200.7 L418.3,199.1 L421.2,197.4 L424.0,195.6 L426.8,193.8 L429.6,192.0 L432.4,190.1 L435.2,188.2 L438.0,186.2 L440.9,184.2 L443.7,182.1 L446.5,180.0 L449.3,177.9 L452.1,175.7 L454.9,173.5 L457.7,171.2 L460.6,168.9 L463.4,166.5 L466.2,164.1 L469.0,161.7 L471.8,159.2 L474.6,156.6 L477.4,154.1 L480.3,151.4 L483.1,148.8 L485.9,146.1 L488.7,143.3 L491.5,140.5 L494.3,137.7 L497.1,134.8 L499.9,131.8 L502.8,128.9 L505.6,125.9 L508.4,122.8 L511.2,119.7 L514.0,116.5 L516.8,113.3 L519.6,110.1 L522.5,106.8 L525.3,103.5 L528.1,100.1 L530.9,96.7 L533.7,93.3 L536.5,89.8 L539.3,86.2 L542.2,82.7 L545.0,79.0 L547.8,75.3 L550.6,71.6 L553.4,67.9 L556.2,64.1 L559.0,60.2 L561.9,56.3 L564.7,52.4 L567.5,48.4 L570.3,44.4 L573.1,40.3 L575.9,36.2 L578.7,32.1 L581.6,27.9 L584.4,23.6 L587.2,19.3 L590.0,15.0" fill="none" style="stroke:currentColor;opacity:.75" stroke-width="2.2"/><line x1="58.0" y1="56.1" x2="199.1" y2="197.5" style="stroke:var(--secondary)" stroke-width="1.8" marker-end="url(#gdarrow)"/><line x1="199.1" y1="197.5" x2="261.2" y2="224.9" style="stroke:var(--secondary)" stroke-width="1.8" marker-end="url(#gdarrow)"/><line x1="261.2" y1="224.9" x2="288.5" y2="230.2" style="stroke:var(--secondary)" stroke-width="1.8" marker-end="url(#gdarrow)"/><line x1="288.5" y1="230.2" x2="300.6" y2="231.2" style="stroke:var(--secondary)" stroke-width="1.8" marker-end="url(#gdarrow)"/><circle cx="58.0" cy="56.1" r="4.5" style="fill:var(--secondary)"/><circle cx="199.1" cy="197.5" r="3.2" style="fill:var(--secondary)"/><circle cx="261.2" cy="224.9" r="3.2" style="fill:var(--secondary)"/><circle cx="288.5" cy="230.2" r="3.2" style="fill:var(--secondary)"/><circle cx="300.6" cy="231.2" r="3.2" style="fill:var(--secondary)"/><line x1="569.0" y1="46.3" x2="424.0" y2="195.6" style="stroke:var(--secondary)" stroke-width="1.8" marker-end="url(#gdarrow)"/><line x1="424.0" y1="195.6" x2="360.1" y2="224.5" style="stroke:var(--secondary)" stroke-width="1.8" marker-end="url(#gdarrow)"/><line x1="360.1" y1="224.5" x2="332.1" y2="230.1" style="stroke:var(--secondary)" stroke-width="1.8" marker-end="url(#gdarrow)"/><line x1="332.1" y1="230.1" x2="319.7" y2="231.2" style="stroke:var(--secondary)" stroke-width="1.8" marker-end="url(#gdarrow)"/><circle cx="569.0" cy="46.3" r="4.5" style="fill:var(--secondary)"/><circle cx="424.0" cy="195.6" r="3.2" style="fill:var(--secondary)"/><circle cx="360.1" cy="224.5" r="3.2" style="fill:var(--secondary)"/><circle cx="332.1" cy="230.1" r="3.2" style="fill:var(--secondary)"/><circle cx="319.7" cy="231.2" r="3.2" style="fill:var(--secondary)"/><circle cx="310.0" cy="231.5" r="4" fill="none" style="stroke:currentColor" stroke-width="1.5"/><text x="310.0" y="251.5" text-anchor="middle" font-size="12" fill="currentColor">מינימום</text><text x="72.0" y="32.5" font-size="12" fill="currentColor" direction="rtl" text-anchor="end" transform="translate(150,0)">נגזרת שלילית ← מגדילים את w</text><text x="583.0" y="32.5" font-size="12" fill="currentColor" direction="rtl" text-anchor="start" transform="translate(-14,0)">נגזרת חיובית ← מקטינים את w</text></svg><figcaption>שתי ריצות של Gradient Descent על אותה פונקציית טעות. משמאל הנגזרת שלילית, ולכן הצעד מגדיל את w; מימין היא חיובית, ולכן הצעד מקטין את w. בשני המקרים הולכים נגד הנגזרת, והצעדים מתקצרים ככל שהשיפוע נעשה מתון.</figcaption></figure>

שימו לב שהצעד פרופורציונלי לנגזרת: כשהשיפוע תלול, הצעדים גדולים, וככל שמתקרבים למינימום והשיפוע מתמתן, הצעדים מתקצרים לבד.

**כשיש הרבה משקלים**, מחשבים נגזרת חלקית לכל אחד מהם. הווקטור של כל הנגזרות החלקיות נקרא **הגרדיאנט (Gradient)**, $\nabla L$. כל נגזרת חלקית היא בדיוק התשובה לשאלה מ[[01-foundations/03-the-learning-model#3.4 איך האלגוריתם מחפש|אלגוריתם הלמידה]]: **כמה המשקל הזה "אשם" בטעות, ולאיזה כיוון.** משקל עם נגזרת גדולה זז הרבה; משקל עם נגזרת קטנה כמעט לא זז.

> [!הגדרה] קצב למידה (Learning Rate)
> המספר $\text{lr}$ שקובע **כמה גדול** הצעד בכל עדכון. גדול מדי והאלגוריתם קופץ מעבר למינימום; קטן מדי והוא זוחל. מה קורה בפועל, ב[[04-from-scratch/17-hyperparameters|מה משפיע על התוצאה]].

## 1.3 הנגזרות של נוירון אחד

בשביל [[04-from-scratch/16-linear-regression|רגרסיה עם נוירון אחד]], ההיפותזה היא $\hat{y} = wx + b$, והטעות היא MSE. הנגזרות:

$$\frac{\partial L}{\partial w} = \frac{-2}{N} \sum_{i=1}^{N} x_i\,(y_i - \hat{y}_i), \qquad \frac{\partial L}{\partial b} = \frac{-2}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)$$

אפשר לקרוא את זה במילים: $y_i - \hat{y}_i$ הוא כמה טעינו בדוגמה $i$. הנגזרת לפי $b$ היא (בערך) ממוצע הטעויות. הנגזרת לפי $w$ זהה, רק שכל טעות מוכפלת ב-$x_i$, כי ההשפעה של $w$ על התחזית גדלה ככל ש-$x_i$ גדול.

> [!example]- הגזירה, צעד אחרי צעד
> $$L = \frac{1}{N}\sum_i (y_i - wx_i - b)^2$$
> לפי כלל השרשרת, הנגזרת של $(\dots)^2$ היא $2(\dots)$ כפול הנגזרת של מה שבפנים. הנגזרת של $y_i - wx_i - b$ לפי $w$ היא $-x_i$, ולפי $b$ היא $-1$:
> $$\frac{\partial L}{\partial w} = \frac{1}{N}\sum_i 2(y_i - \hat{y}_i)(-x_i), \qquad \frac{\partial L}{\partial b} = \frac{1}{N}\sum_i 2(y_i - \hat{y}_i)(-1)$$

> [!info]- חישוב הנגזרות עם SymPy
> **SymPy** היא ספריית פייתון ל**מתמטיקה סימבולית**: בניגוד ל-NumPy ול-PyTorch, שעובדות עם מספרים ומערכים, היא עובדת עם משתנים וביטויים אלגבריים מדויקים, כמו שעושים על דף. אפשר לתת לה לגזור במקומנו:
> ```python
> import sympy as sp
> w, b, x, y = sp.symbols('w b x y')
> L = (y - (w*x + b))**2
> sp.diff(L, w)    # -2*x*(y - (w*x + b))   =  dL_dw
> sp.diff(L, b)    # -2*(y - (w*x + b))     =  dL_db
> ```
> אלה בדיוק הנגזרות שלמעלה, לדוגמה אחת (בלי הממוצע).

## 1.4 לולאת האימון

```mermaid
flowchart LR
    A["אתחול:<br/>משקלים אקראיים"] --> B["Forward:<br/>חיזוי ŷ"]
    B --> C["Loss:<br/>MSE(ŷ, y)"]
    C --> D["Gradient:<br/>∂L/∂w, ∂L/∂b"]
    D --> E["Update:<br/>w -= lr · ∂L/∂w"]
    E -->|"epoch הבא"| B
```

> [!הגדרה] Epoch
> מעבר אחד מלא על כל דאטה האימון. אימון של 500 epochs = 500 פעמים הלולאה שלמעלה (כשמחשבים את הנגזרת על כל הדאטה בבת אחת).

```python
for _ in range(epochs):
    preds = n.forward(x)                    # Forward
    loss = mse(preds, y)                    # Loss
    dw = (-2 / x.shape[0]) * torch.sum(x * (y - preds))   # Gradient
    db = (-2 / x.shape[0]) * torch.sum(y - preds)
    n._w -= lr * dw                         # Update
    n._b -= lr * db
```

> [!אמלק] אמל"ק
> - **MSE** $= \frac{1}{N}\sum(\hat{y}_i - y_i)^2$: מרחק בין התחזיות לתשובות, בנקודות הדאטה.
> - **Gradient Descent:** גוזרים את הטעות בנקודה הנוכחית, וזזים **נגד** הנגזרת: $w \leftarrow w - \text{lr}\cdot\frac{\partial L}{\partial w}$. נגזרת חיובית ← מקטינים; שלילית ← מגדילים.
> - **הגרדיאנט** = וקטור כל הנגזרות החלקיות. כל אחת אומרת כמה המשקל "אשם" בטעות.
> - **הלולאה:** Forward ← Loss ← Gradient ← Update, שוב ושוב (Epochs).

## ראו גם

- [[04-from-scratch/16-linear-regression|רגרסיה עם נוירון אחד]]: הלולאה הזו רצה על דאטה.
- [[02-neural-networks/08-activation-functions#2.3 פונקציית המדרגה, ולמה היא לא טובה|פונקציית המדרגה]]: למה נגזרת 0 הורגת את הלמידה.
- [[04-from-scratch/18-binary-classification|סיווג בינארי]]: אותו דבר, עם סיגמואיד וכלל השרשרת.
- [[05-pytorch-networks/20-the-training-recipe|מתכון האימון]]: PyTorch מחשבת את הנגזרות לבד (`loss.backward()`).
