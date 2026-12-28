---
publish: true
url: 07-cnn/29-layers-and-structure
description: "השכבות שמסביב לקונבולוציה: Max ו-Average Pooling, ‏Global Average Pooling, ‏BatchNorm (ולמה הוא מתנהג אחרת באימון), Dropout2d ואקטיבציות. איך מרכיבים מהן רשת שלמה, ו-LeNet-5 שכבה אחרי שכבה."
---
# חלק 29: Pooling, BatchNorm ומבנה הרשת

קונבולוציה היא הלב, אבל רשת אמיתית צריכה עוד כמה שכבות סביבה: שכבה ש**מקטינה**, שכבה ש**מייצבת**, ו**אקטיבציה**. בסוף העמוד מרכיבים מהן רשת שלמה.

## 4.1 Pooling: להקטין ולשמור את החשוב

> [!הגדרה] Pooling
> שכבה שמחלקת כל מפת מאפיינים לריבועים קטנים (בדרך כלל $2 \times 2$, בצעד 2), ומחליפה כל ריבוע **במספר אחד**: הגבוה ביותר (**Max Pooling**) או הממוצע (**Average Pooling**). פועלת על כל ערוץ בנפרד, ו**אין לה פרמטרים**.

<figure class="dl-fig"><svg viewBox="0 0 470 228" width="470" role="img" aria-label="2 by 2 max pooling and average pooling on a 4 by 4 input" xmlns="http://www.w3.org/2000/svg" font-family="inherit"><text x="102" y="32" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">קלט (4×4)</text><rect x="30" y="50" width="144" height="144" style="fill:var(--lightgray)"/><rect x="66" y="50" width="36" height="36" style="fill:var(--secondary);fill-opacity:.22"/><rect x="30" y="50" width="36" height="36" style="fill:var(--secondary);fill-opacity:.22"/><rect x="66" y="86" width="36" height="36" style="fill:var(--secondary);fill-opacity:.22"/><rect x="138" y="122" width="36" height="36" style="fill:var(--secondary);fill-opacity:.22"/><rect x="138" y="158" width="36" height="36" style="fill:var(--secondary);fill-opacity:.22"/><rect x="102" y="122" width="36" height="36" style="fill:var(--secondary);fill-opacity:.22"/><rect x="30" y="86" width="36" height="36" style="fill:var(--secondary);fill-opacity:.22"/><rect x="102" y="158" width="36" height="36" style="fill:var(--secondary);fill-opacity:.22"/><path d="M30,50h144v144h-144zM66,50v144M102,50v144M138,50v144M30,86h144M30,122h144M30,158h144" fill="none" style="stroke:currentColor;stroke-opacity:.55"/><text x="48" y="73.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">1</text><text x="84" y="73.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">3</text><text x="120" y="73.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">2</text><text x="156" y="73.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">1</text><text x="48" y="109.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">4</text><text x="84" y="109.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">6</text><text x="120" y="109.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">5</text><text x="156" y="109.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">0</text><text x="48" y="145.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">7</text><text x="84" y="145.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">2</text><text x="120" y="145.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">8</text><text x="156" y="145.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">3</text><text x="48" y="181.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">1</text><text x="84" y="181.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">9</text><text x="120" y="181.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">4</text><text x="156" y="181.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">6</text><rect x="30" y="50" width="72" height="72" fill="none" style="stroke:currentColor" stroke-width="2.2"/><rect x="102" y="50" width="72" height="72" fill="none" style="stroke:currentColor" stroke-width="2.2"/><rect x="30" y="122" width="72" height="72" fill="none" style="stroke:currentColor" stroke-width="2.2"/><rect x="102" y="122" width="72" height="72" fill="none" style="stroke:currentColor" stroke-width="2.2"/><g style="stroke:currentColor" opacity=".6" stroke-width="1.6" fill="none"><line x1="186.0" y1="93.2" x2="252.0" y2="71.6"/><polyline points="247.0,76.5 252.0,71.6 245.1,70.7"/></g><g style="stroke:currentColor" opacity=".6" stroke-width="1.6" fill="none"><line x1="186.0" y1="150.8" x2="252.0" y2="179.6"/><polyline points="245.0,179.9 252.0,179.6 247.4,174.3"/></g><text x="298" y="32" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor" direction="ltr">Max Pooling</text><rect x="262" y="42" width="72" height="72" style="fill:var(--lightgray)"/><rect x="298" y="78" width="36" height="36" style="fill:var(--secondary);fill-opacity:.22"/><rect x="262" y="42" width="36" height="36" style="fill:var(--secondary);fill-opacity:.22"/><path d="M262,42h72v72h-72zM298,42v72M262,78h72" fill="none" style="stroke:currentColor;stroke-opacity:.55"/><text x="280" y="65.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">6</text><text x="316" y="65.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">5</text><text x="280" y="101.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">9</text><text x="316" y="101.0" text-anchor="middle" font-size="14" fill="currentColor" direction="ltr">8</text><text x="348" y="83" text-anchor="end" font-size="12" fill="currentColor" opacity=".85">הגבוה מכל ריבוע</text><text x="298" y="139" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor" direction="ltr">Average Pooling</text><rect x="262" y="149.0" width="72" height="72" style="fill:var(--lightgray)"/><rect x="298" y="185.0" width="36" height="36" style="fill:var(--secondary);fill-opacity:.22"/><rect x="262" y="149.0" width="36" height="36" style="fill:var(--secondary);fill-opacity:.22"/><path d="M262,149.0h72v72h-72zM298,149.0v72M262,185.0h72" fill="none" style="stroke:currentColor;stroke-opacity:.55"/><text x="280" y="171.7" text-anchor="middle" font-size="13" fill="currentColor" direction="ltr">3.5</text><text x="316" y="171.7" text-anchor="middle" font-size="13" fill="currentColor" direction="ltr">2</text><text x="280" y="207.7" text-anchor="middle" font-size="13" fill="currentColor" direction="ltr">4.75</text><text x="316" y="207.7" text-anchor="middle" font-size="13" fill="currentColor" direction="ltr">5.25</text><text x="348" y="190" text-anchor="end" font-size="12" fill="currentColor" opacity=".85">הממוצע של כל ריבוע</text></svg><figcaption>חלון של <span dir="ltr">2×2</span> בצעד 2: כל ריבוע הופך למספר אחד, והמפה קטנה פי 2 בכל ממד. Max שומר את התגובה החזקה ביותר בכל ריבוע ("האם התבנית הופיעה איפשהו כאן?"), ו-Average את הממוצע. אין כאן שום משקל ללמוד.</figcaption></figure>

למה זה טוב?

1. **חוסך חישוב:** כל Pooling של $2 \times 2$ מקטין את המפה פי 4, וכל השכבות אחריו זולות פי 4.
2. **עמידות להזזות קטנות:** אם התבנית זזה פיקסל בתוך הריבוע, ה-Max לא משתנה. זה מקור ה-[[ז - רשתות קונבולוציה/27 - פעולת הקונבולוציה#2.6 מה קורה כשהתמונה זזה|Invariance]] שקונבולוציה לבדה לא נותנת, ובדיוק מה שעשו [[ז - רשתות קונבולוציה/26 - למה רשת מיוחדת לתמונות#1.5 השראה מהמוח|התאים המורכבים]] במוח.
3. **מגדיל את השדה הקולט:** אחרי הקטנה, כל קונבולוציה "רואה" [[ז - רשתות קונבולוציה/28 - היפר-פרמטרים — גודל, צעד וריפוד#3.6 השדה הקולט|שטח כפול]] מהתמונה המקורית.

גודל הפלט מחושב [[ז - רשתות קונבולוציה/28 - היפר-פרמטרים — גודל, צעד וריפוד#3.5 הנוסחה|באותה נוסחה]] כמו בקונבולוציה. ומספר הערוצים לא משתנה.

[!שאלה]
קלט: $\begin{pmatrix} 12 & 5 & 3 & 10 \\ 1 & 8 & 2 & 4 \\ 7 & 0 & 6 & 8 \\ 2 & 3 & 1 & 5 \end{pmatrix}$, ופלט: $\begin{pmatrix} 12 & 10 \\ 7 & 8 \end{pmatrix}$. איזו פעולה הופעלה?

[!תשובה]
**Max Pooling** של $2 \times 2$ בצעד 2: בכל אחד מארבעת הריבועים נשאר הגבוה ($12$, $10$, $7$, $8$). ‏Average Pooling היה נותן $\begin{pmatrix} 6.5 & 4.75 \\ 3 & 5 \end{pmatrix}$.

**Global Average Pooling (GAP).** מקרה קיצוני: הריבוע הוא **כל המפה**. כל ערוץ הופך למספר אחד, הממוצע שלו. למשל, $512 \times 7 \times 7$ הופך ל-512 מספרים. כך נראה הסוף של רוב הרשתות המודרניות: במקום לשטח ($512 \cdot 7 \cdot 7 = 25{,}088$ מספרים) ולחבר לשכבת Linear ענקית, עושים GAP ואז Linear קטנה. זה חוסך עשרות מיליוני פרמטרים, ונותן בונוס: הרשת עובדת על תמונה **בכל גודל**, כי מכל גודל מפה יוצא מספר אחד לכל ערוץ.

## 4.2 BatchNorm: לייצב את מה שעובר בין השכבות

ב-[[ה - רשתות ב-PyTorch/19 - מתכון האימון ב-PyTorch#1.2 הדאטה: Iris|Iris]] נרמלנו את הקלט (ממוצע 0, סטיית תקן 1), וזה עזר לאימון להתכנס. אבל מה עם מה שעובר **בתוך** הרשת? בכל צעד המשקלים משתנים, ואיתם ההתפלגות של מה שכל שכבה מקבלת. **BatchNorm** מנרמל גם שם, בכל שכבה ובכל אצווה.

> [!הגדרה] Batch Normalization
> לכל **ערוץ** בנפרד, על כל הערכים שלו באצווה (כל התמונות, כל הפיקסלים):
> 1. **מנרמלים:** $\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}$, כאשר $\mu$ ו-$\sigma^2$ הם הממוצע והשונות של הערוץ באצווה, ו-$\epsilon$ מספר זעיר שמונע חלוקה באפס.
> 2. **מזיזים ומותחים:** $y = \gamma \hat{x} + \beta$. ‏$\gamma$ ו-$\beta$ **נלמדים**, כך שהרשת יכולה "לבטל" את הנרמול, אם זה מה שעוזר.

התוצאה: אימון יציב ומהיר יותר, שסובל קצבי למידה גבוהים יותר. היום זה רכיב סטנדרטי כמעט בכל CNN.

> [!מלכודת] BatchNorm מתנהג אחרת באימון ובבדיקה
> - **באימון:** משתמש בממוצע ובשונות של **האצווה הנוכחית**, ובמקביל שומר ממוצע רץ שלהם.
> - **בבדיקה:** משתמש ב**ממוצע הרץ** ששמר. אחרת, התחזית לתמונה אחת הייתה תלויה בתמונות האחרות שבמקרה נמצאות איתה באצווה.
>
> לכן, כמו ב-[[ו - PyTorch מבפנים/24 - אבני הבניין של רשת#3.3 אקטיבציות, Sequential ו-Dropout|Dropout]], חייבים `model.eval()` לפני בדיקה.

עוד שני פרטים: לשכבה עם $C$ ערוצים יש $2C$ פרמטרים נלמדים ($\gamma$, $\beta$) ועוד $2C$ ערכים שמורים (הממוצע והשונות הרצים), שלא נלמדים ב-Backpropagation. וקונבולוציה שאחריה בא BatchNorm נכתבת בדרך כלל עם `bias=False`: הנרמול מחסיר ממילא את הממוצע, כך שההטיה הייתה מתבטלת, ו-$\beta$ עושה את העבודה שלה.

## 4.3 Dropout2d ואקטיבציות

**Dropout2d.** [[ו - PyTorch מבפנים/24 - אבני הבניין של רשת#3.3 אקטיבציות, Sequential ו-Dropout|Dropout]] רגיל מאפס ערכים בודדים. בתמונה זה כמעט לא עוזר: פיקסלים שכנים דומים מאוד, והרשת "משלימה" את החסר מהשכנים. `nn.Dropout2d` מאפס **ערוצים שלמים**, כלומר מפת מאפיינים שלמה, וכך מכריח את הרשת לא לסמוך על תבנית אחת.

**אקטיבציות.** [[ב - רשתות נוירונים/08 - פונקציות אקטיבציה#2.5 ReLU ופונקציות נוספות|ReLU]] הייתה אחד השדרוגים המרכזיים של AlexNet: הנגזרת שלה היא 1 לכל ערך חיובי, ולכן הגרדיאנט לא "דועך" בדרך אחורה דרך הרבה שכבות, כמו בסיגמואיד. ויש לה גרסאות: LeakyReLU (שיפוע קטן גם לשליליים), GELU ו-SiLU (גרסאות חלקות). הכלל: **מתחילים מ-ReLU**. בפלט: סיגמואיד לבינארי, Softmax לכמה מחלקות (ו[[ו - PyTorch מבפנים/24 - אבני הבניין של רשת#3.4 פונקציות טעות|בתוך פונקציית הטעות]], לא במודל).

## 4.4 מרכיבים רשת

כמעט כל CNN קלאסית חוזרת על אותה תבנית:

```mermaid
flowchart LR
    I["תמונה"] --> B1["בלוק<br/>Conv → BN → ReLU<br/>(פעם או פעמיים)"]
    B1 --> P1["Pool"]
    P1 --> B2["בלוק"]
    B2 --> P2["Pool"]
    P2 --> M["..."]
    M --> H["ראש<br/>Flatten או GAP<br/>→ Linear"]
    H --> O["Logits"]
```

- **הבלוק:** קונבולוציה ← BatchNorm ← ReLU. זה הסדר המקובל.
- **לאורך הרשת:** הגובה והרוחב **קטנים** (כל Pool חוצה אותם), ומספר הערוצים **גדל** (בדרך כלל מוכפל). התמונה הופכת מ"הרבה פיקסלים, מעט תכונות" ל"מעט מיקומים, הרבה תכונות", וזה בדיוק המעבר מקצוות פשוטים לתבניות מופשטות.
- **הראש:** שיטוח או GAP, ואז Linear שנותנת ציון לכל מחלקה.

למשל, הרשת שנבנה ב[[ז - רשתות קונבולוציה/31 - CNN בקוד — מ-NumPy ועד CIFAR-10#6.2 SimpleCNN ל-CIFAR-10|CNN בקוד]]: ‏$3 \times 32 \times 32 \to 32 \times 16 \times 16 \to 64 \times 8 \times 8 \to 128 \times 4 \times 4 \to 10$.

## 4.5 LeNet-5, שכבה אחרי שכבה

הרשת של לקון, מ-1998, לזיהוי ספרות בגווני אפור של $32 \times 32$. היא כבר בנויה בדיוק לפי התבנית:

| שכבה | מה היא | הפלט | פרמטרים |
| --- | --- | --- | --- |
| C1 | Conv, ‏6 מסננים $5 \times 5$ | $6 \times 28 \times 28$ | 156 |
| S2 | Average Pooling | $6 \times 14 \times 14$ | 0 |
| C3 | Conv, ‏16 מסננים $5 \times 5$ | $16 \times 10 \times 10$ | 2,416 |
| S4 | Average Pooling | $16 \times 5 \times 5$ | 0 |
| C5 | Conv, ‏120 מסננים $5 \times 5$ | $120 \times 1 \times 1$ | 48,120 |
| F6 | Linear | 84 | 10,164 |
| פלט | Linear | 10 | 850 |
| | | **סה"כ** | **61,706** |

כמה דברים לשים לב אליהם:

- **הצורות:** $32 \to 28 \to 14 \to 10 \to 5 \to 1$. כל קונבולוציה בלי ריפוד מורידה 4 ($K - 1$), וכל Pooling חוצה.
- **C5** היא קונבולוציה של $5 \times 5$ על קלט של $5 \times 5$: יש לה מיקום אחד בלבד, ולכן היא בעצם **שכבת Linear** בתחפושת.
- **רוב הפרמטרים בסוף:** C5 ו-F6 מחזיקות 94% מהרשת, אף שכל העבודה המרחבית נעשתה בשכבות הזולות שלפניהן. זו הסיבה שרשתות מודרניות החליפו את הסוף הזה ב-GAP.
- **סך הכול 61,706**, כל הרשת. ה-MLP מ[[ז - רשתות קונבולוציה/26 - למה רשת מיוחדת לתמונות#1.3 מה הבעיה עם MLP|העמוד הראשון]] היה צריך פי 2,400 מזה, לשכבה הראשונה בלבד.
- בגרסה המקורית האקטיבציות היו tanh וה-Pooling ממוצע. היום הייתם כותבים ReLU ו-Max.

> [!אמלק] אמל"ק
> - **Pooling** ($2 \times 2$, צעד 2): מקטין פי 4, עמיד להזזות קטנות, מגדיל את השדה הקולט. **Max** שומר את הגבוה, **Average** את הממוצע. **אין פרמטרים.**
> - **GAP:** כל ערוץ ← מספר אחד. מחליף שכבות Linear ענקיות בסוף הרשת, ומאפשר כל גודל תמונה.
> - **BatchNorm:** מנרמל כל ערוץ על האצווה, ואז $\gamma \hat{x} + \beta$ נלמדים. מייצב ומאיץ. באימון סטטיסטיקה של האצווה, בבדיקה ממוצע רץ, ולכן `eval()`. לפניו: `bias=False`.
> - **Dropout2d** מאפס ערוצים שלמים. **ReLU** כברירת מחדל.
> - **התבנית:** ‏[Conv ← BN ← ReLU] ← Pool, שוב ושוב, ואז ראש. הגובה והרוחב יורדים, הערוצים עולים.
> - **LeNet-5:** ‏$32 \to 28 \to 14 \to 10 \to 5 \to 1$, ‏61,706 פרמטרים, רובם בסוף.

## ראו גם

- [[ז - רשתות קונבולוציה/28 - היפר-פרמטרים — גודל, צעד וריפוד|היפר-פרמטרים]]: הנוסחה של גודל הפלט, שמתאימה גם ל-Pooling.
- [[ב - רשתות נוירונים/08 - פונקציות אקטיבציה|פונקציות אקטיבציה]]: ReLU וסיגמואיד מקרוב.
- [[ז - רשתות קונבולוציה/30 - איך CNN לומדת|איך CNN לומדת]]: איך הגרדיאנט עובר דרך Pooling ו-ReLU.
- [[ז - רשתות קונבולוציה/32 - ארכיטקטורות מפורסמות ומה הלאה|ארכיטקטורות מפורסמות]]: מה בא אחרי LeNet.
- [[ט - רגולריזציה, אופטימיזציה ו-ResNets/42 - גרדיאנטים יציבים — אתחול ונרמול#4.3 נרמול: לתקן בכל שכבה מחדש|משפחת הנרמול]]: מתי BatchNorm לא מתאים, ומה יש במקומו.
- [[ט - רגולריזציה, אופטימיזציה ו-ResNets/53 - EDSR, מדדים ופונקציות טעות#15.1 SRResNet ו-EDSR: למחוק את BatchNorm|EDSR]]: משימה שבה BatchNorm דווקא מזיק.
