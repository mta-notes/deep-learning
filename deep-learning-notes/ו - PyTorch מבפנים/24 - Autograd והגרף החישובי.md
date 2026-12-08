---
publish: true
url: 06-pytorch-internals/24-autograd
description: "איך loss.backward() יודע לגזור כל רשת: הגרף החישובי שנבנה תוך כדי ריצה, כלל השרשרת בכל צומת, עלים ו-grad_fn, נגזרות שמצטברות, ומתי לכבות את המעקב (no_grad, detach)."
---
# חלק 24: Autograd והגרף החישובי

ב[[ד - מימוש מאפס/15 - פונקציית טעות ו-Gradient Descent#1.3 הנגזרות של נוירון אחד|מימוש מאפס]] גזרנו ביד נוירון אחד, וב[[ד - מימוש מאפס/18 - סיווג בינארי עם נוירון אחד#4.5 חישוב הגרדיאנט|סיווג הבינארי]] כבר היינו צריכים את כלל השרשרת, דרך הסיגמואיד. שם גם בדקנו את התוצאה מול Autograd, וקיבלנו אותו גרדיאנט בדיוק. ברשת עם מיליוני משקלים אין סיכוי לגזור ביד. אז איך `loss.backward()` עושה את זה, לכל רשת שנכתוב?

התשובה בשני רעיונות:

1. **בדרך קדימה**, תוך כדי החישוב, PyTorch **רושם** כל פעולה, ובונה ממנה גרף.
2. **בדרך אחורה**, `backward()` עובר על הגרף בכיוון ההפוך, ובכל צומת מפעיל את **כלל השרשרת**.

## 2.1 הגרף החישובי

> [!הגדרה] גרף חישובי (Computational Graph)
> גרף שבו כל צומת הוא ערך שחושב, וכל חץ אומר "הערך הזה חושב מהערך ההוא". זה **DAG** (Directed Acyclic Graph): לחצים יש כיוון, ואין מעגלים, כי שום ערך לא יכול להיות מחושב מעצמו. בגלל זה תמיד יש סדר ברור: קדימה מהקלט לטעות, ואחורה מהטעות לקלט.

נעבוד עם פונקציה קטנה: $L = (w \cdot x + b)^2$, עם $x = 2$, $w = 3$, $b = 1$. PyTorch מפרקת אותה לשלוש פעולות פשוטות:

$$u = w \cdot x = 6, \qquad y = u + b = 7, \qquad L = y^2 = 49$$

<figure class="dl-fig"><svg viewBox="0 0 640 296" width="640" role="img" aria-label="computational graph of L = (w x + b) squared with forward values and backward gradients" xmlns="http://www.w3.org/2000/svg" font-family="inherit"><g style="stroke:currentColor" opacity=".6" stroke-width="1.6" fill="none"><line x1="116.0" y1="78.0" x2="193.0" y2="105.0"/><polyline points="186.0,105.8 193.0,105.0 188.1,100.0"/></g><g style="stroke:currentColor" opacity=".6" stroke-width="1.6" fill="none"><line x1="116.0" y1="152.0" x2="193.0" y2="125.0"/><polyline points="188.1,130.0 193.0,125.0 186.0,124.2"/></g><g style="stroke:currentColor" opacity=".6" stroke-width="1.6" fill="none"><line x1="287.0" y1="125.0" x2="363.0" y2="148.0"/><polyline points="356.1,149.1 363.0,148.0 357.8,143.3"/></g><g style="stroke:currentColor" opacity=".6" stroke-width="1.6" fill="none"><line x1="286.0" y1="197.0" x2="363.0" y2="172.0"/><polyline points="357.9,176.8 363.0,172.0 356.1,171.1"/></g><g style="stroke:currentColor" opacity=".6" stroke-width="1.6" fill="none"><line x1="457.0" y1="160.0" x2="523.0" y2="160.0"/><polyline points="516.7,163.0 523.0,160.0 516.7,157.0"/></g><rect x="24.0" y="47.0" width="92" height="46" rx="23.0" style="fill:var(--lightgray);stroke:currentColor;stroke-opacity:.55"/><text x="70" y="75" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor" direction="ltr">w = 3</text><rect x="24.0" y="137.0" width="92" height="46" rx="23.0" style="fill:var(--lightgray);stroke:currentColor;stroke-opacity:.55"/><text x="70" y="165" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor" direction="ltr">x = 2</text><rect x="194.0" y="182.0" width="92" height="46" rx="23.0" style="fill:var(--lightgray);stroke:currentColor;stroke-opacity:.55"/><text x="240" y="210" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor" direction="ltr">b = 1</text><rect x="194.0" y="92.0" width="92" height="46" rx="8" style="fill:var(--light);stroke:currentColor;stroke-opacity:.55"/><text x="240" y="111" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor" direction="ltr">u = w · x</text><text x="240" y="129" text-anchor="middle" font-size="12" fill="currentColor" opacity=".85" direction="ltr">= 6</text><rect x="364.0" y="137.0" width="92" height="46" rx="8" style="fill:var(--light);stroke:currentColor;stroke-opacity:.55"/><text x="410" y="156" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor" direction="ltr">y = u + b</text><text x="410" y="174" text-anchor="middle" font-size="12" fill="currentColor" opacity=".85" direction="ltr">= 7</text><rect x="524.0" y="137.0" width="92" height="46" rx="8" style="fill:var(--light);stroke:currentColor;stroke-opacity:.55"/><text x="570" y="156" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor" direction="ltr">L = y²</text><text x="570" y="174" text-anchor="middle" font-size="12" fill="currentColor" opacity=".85" direction="ltr">= 49</text><text x="70" y="38" text-anchor="middle" font-size="12" font-weight="600" style="fill:var(--secondary)" direction="ltr">∂L/∂w = 28</text><text x="70" y="200" text-anchor="middle" font-size="12" font-weight="600" style="fill:var(--secondary)" direction="ltr">∂L/∂x = 42</text><text x="238" y="245" text-anchor="middle" font-size="12" font-weight="600" style="fill:var(--secondary)" direction="ltr">∂L/∂b = 14</text><text x="240" y="83" text-anchor="middle" font-size="12" font-weight="600" style="fill:var(--secondary)" direction="ltr">∂L/∂u = 14</text><text x="410" y="128" text-anchor="middle" font-size="12" font-weight="600" style="fill:var(--secondary)" direction="ltr">∂L/∂y = 14</text><text x="570" y="128" text-anchor="middle" font-size="12" font-weight="600" style="fill:var(--secondary)" direction="ltr">∂L/∂L = 1</text><text x="320" y="18" text-anchor="middle" font-size="12" fill="currentColor" opacity=".85">קדימה (Forward): מחשבים את הערכים משמאל לימין, ו-PyTorch רושם את הגרף</text><g style="stroke:var(--secondary)" stroke-width="2" stroke-dasharray="6 4" fill="none"><line x1="600" y1="262" x2="60" y2="262"/><polyline points="68,256 60,262 68,268"/></g><text x="330" y="284" text-anchor="middle" font-size="12" style="fill:var(--secondary)">אחורה (Backward): חוזרים מימין לשמאל, ובכל צומת כופלים בנגזרת המקומית</text></svg><figcaption>הגרף של הדוגמה. בשחור, הערכים שחושבו קדימה. בכחול, הנגזרות שמתקבלות בדרך אחורה: כל אחת אומרת <b>כמה L משתנה</b> כשמזיזים את הערך הזה קצת.</figcaption></figure>

ועכשיו אחורה. הסוד הוא שכל צומת צריך לדעת רק **את הנגזרת המקומית שלו**: איך הפלט שלו משתנה כשהקלט שלו משתנה. את השאר עושה הכפל:

| צומת | נגזרת מקומית | כפול מה שהגיע מימין | התוצאה |
| --- | --- | --- | --- |
| $L = y^2$ | $\frac{\partial L}{\partial y} = 2y = 14$ | (זו ההתחלה) | $\frac{\partial L}{\partial y} = 14$ |
| $y = u + b$ | $\frac{\partial y}{\partial u} = 1$, $\frac{\partial y}{\partial b} = 1$ | $14$ | $\frac{\partial L}{\partial u} = 14$, $\frac{\partial L}{\partial b} = 14$ |
| $u = w \cdot x$ | $\frac{\partial u}{\partial w} = x = 2$, $\frac{\partial u}{\partial x} = w = 3$ | $14$ | $\frac{\partial L}{\partial w} = 28$, $\frac{\partial L}{\partial x} = 42$ |

זה כל הקסם: **נגזרת מקומית, כפול מה שהגיע מלמעלה**, צומת אחרי צומת. לא משנה אם יש שלושה צמתים או מיליארד, החוק זהה. ו-PyTorch מכירה את הנגזרת המקומית של כל פעולה שלה (חיבור, כפל, `exp`, ReLU, קונבולוציה...), אז היא יכולה לגזור כל שילוב שלהן.

```python
x = torch.tensor(2.0, requires_grad=True)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

u = w * x          # 6
y = u + b          # 7
L = y ** 2         # 49: הגרף נבנה תוך כדי השורות האלה

L.backward()       # חוזר על הגרף אחורה
w.grad             # 28
x.grad             # 42
b.grad             # 14
```

[!שאלה]
אותה פונקציה, אבל עכשיו $x = 1$ (ועדיין $w = 3$, $b = 1$). כמה יהיה `w.grad`?

[!תשובה]
קדימה: $u = 3$, $y = 4$, $L = 16$. אחורה: $\frac{\partial L}{\partial y} = 2 \cdot 4 = 8$, ואז $\frac{\partial L}{\partial w} = 8 \cdot x = 8$.

## 2.2 עלים, grad_fn ו-.grad

שלושה מושגים שמסבירים מה קורה מאחורי הקלעים:

- **עלה (Leaf):** טנזור שיצרנו בעצמנו עם `requires_grad=True`. אלה **המשקלים**, וזה בשבילם בכלל מחשבים נגזרות. ב-`nn.Linear` המשקלים מסומנים כך [[ו - PyTorch מבפנים/25 - אבני הבניין של רשת#3.2 nn.Linear: שכבה שלמה בשורה|אוטומטית]].
- **`grad_fn`:** כל טנזור שנוצר מפעולה על טנזור במעקב **זוכר מי יצר אותו**. למשל, `y.grad_fn` הוא `<AddBackward0>`. ככה הגרף נשמר: לא במבנה נפרד, אלא בתוך הטנזורים עצמם, כל אחד עם מצביע אחורה.
- **`.grad`:** אחרי `backward()`, הנגזרת של הטעות לפי כל עלה יושבת ב-`.grad` שלו. משם [[ו - PyTorch מבפנים/25 - אבני הבניין של רשת#3.5 אופטימייזרים: מי מזיז את המשקלים|האופטימייזר]] קורא אותה כשהוא מעדכן.

```python
x = torch.tensor([3.0], requires_grad=True)
y = x**2 + 5
y.backward()
x.grad             # 6.0, כי הנגזרת של x²+5 היא 2x, ו-2·3 = 6
```

`backward()` נקרא על **סקלר**: הטעות. זה הגיוני, כי השאלה שהוא עונה עליה היא "איך מספר אחד (הטעות) משתנה כשמזיזים כל משקל".

ברשת אמיתית הקלט לא מסומן ב-`requires_grad`, כי לא לומדים אותו. בדוגמה סימנו גם את $x$ רק כדי לראות שאפשר: הנגזרת לפי הקלט אומרת אילו חלקים בקלט השפיעו על התוצאה, ובזה משתמשים כדי [[ז - רשתות קונבולוציה/33 - ארכיטקטורות מפורסמות ומה הלאה#7.5 לאן המודל מסתכל: Grad-CAM|לבדוק לאן רשת מסתכלת]].

## 2.3 נגזרות מצטברות

```python
x = torch.tensor([2.0], requires_grad=True)

y1 = x * 3
y1.backward()
x.grad             # 3.0

y2 = x * 5
y2.backward()
x.grad             # 8.0 !  ‏3 + 5: הנגזרת החדשה נוספה לישנה
```

`backward()` **מוסיף** ל-`.grad`, ולא מחליף. זו לא תקלה: כשמשקל משפיע על הטעות בכמה מסלולים בגרף, הנגזרות מכל המסלולים צריכות להסתכם, וגם אפשר לנצל את זה בכוונה כדי לצבור גרדיאנטים מכמה אצוות קטנות לפני עדכון אחד. אבל המשמעות היא שבין צעד אימון אחד לבא **חייבים לאפס**: `x.grad.zero_()`, או בלולאת אימון, `optimizer.zero_grad()`. זו בדיוק [[ה - רשתות ב-PyTorch/20 - מתכון האימון ב-PyTorch#1.5 לולאת האימון: ארבעה צעדים|המלכודת מהמתכון]].

[!שאלה]
`x = torch.tensor([2.0], requires_grad=True)`, ומריצים שלוש פעמים `(x * 3).backward()` בלי לאפס. כמה יהיה `x.grad`?

[!תשובה]
$3 + 3 + 3 = 9$. כל קריאה מוסיפה 3.

## 2.4 מתי לא לעקוב: no_grad ו-detach

לבנות את הגרף עולה זיכרון: כל תוצאת ביניים נשמרת, כי הדרך אחורה צריכה אותה. כשלא מתכוונים לגזור, עדיף לכבות את המעקב.

- **`torch.no_grad()`:** בתוך הבלוק, PyTorch לא בונה גרף. משתמשים בזה **בבדיקה** (Validation, Test) ובחיזוי, וזה חוסך בערך חצי מהזיכרון ומאיץ. אפשר גם כ-decorator, `@torch.no_grad()` מעל פונקציה. הגרסה החדשה והקפדנית יותר היא `torch.inference_mode()`.
- **`detach()`:** מחזיר טנזור עם **אותם מספרים** (אותו זיכרון), אבל **מנותק מהגרף**: מבחינת Autograd, הוא קבוע. בגלל זה [[ד - מימוש מאפס/18 - סיווג בינארי עם נוירון אחד#4.5 חישוב הגרדיאנט|בגרדיאנט הידני]] היה `preds.detach()`: החישוב הידני לא אמור להיכנס לגרף.

```python
x = torch.tensor([2.0], requires_grad=True)

with torch.no_grad():
    y = x * 3
y.requires_grad        # False: לא נבנה גרף

z = (x ** 2).detach()
z.requires_grad        # False: אותם מספרים, בלי היסטוריה
```

> [!מלכודת] פעולות "במקום" (In-place)
> פעולות שמסתיימות ב-`_`, כמו `add_` או `mul_`, משנות את הטנזור **במקום**, בלי ליצור חדש. אם הדרך אחורה צריכה את הערך הישן (וברוב הפעולות היא צריכה), הוא נדרס, ו-PyTorch עוצרת עם `RuntimeError`. כלל אצבע: **אל תשנו במקום טנזורים שבמעקב**. האופטימייזר עצמו כן מעדכן את המשקלים במקום, אבל הוא עושה את זה בתוך `no_grad`, בדיוק בגלל זה.

> [!info]- למתקדמים: מה עוד Autograd יודע לעשות
> - **פלט שאינו סקלר:** אם $y$ הוא וקטור, צריך להגיד ל-`backward` איך לשקלל את הרכיבים שלו: `y.backward(gradient=v)` מחשב $v^T J$, כאשר $J$ היא מטריצת כל הנגזרות $\frac{\partial y_i}{\partial x_j}$ (היעקוביאן). למשל, `x = [1, 2, 3]`, `y = 2x`, `v = [1, 0.1, 0.001]` נותן `x.grad = [2, 0.2, 0.002]`.
> - **פעולה משלכם:** יורשים מ-`torch.autograd.Function` וכותבים גם `forward` וגם `backward` (את הנגזרת המקומית) בעצמכם. `ctx.save_for_backward(x)` שומר את מה שהדרך אחורה תצטרך:
>   ```python
>   class Cube(torch.autograd.Function):
>       @staticmethod
>       def forward(ctx, x):
>           ctx.save_for_backward(x)
>           return x ** 3
>       @staticmethod
>       def backward(ctx, grad_output):
>           x, = ctx.saved_tensors
>           return grad_output * 3 * x ** 2    # נגזרת מקומית, כפול מה שהגיע מלמעלה
>   ```
> - **נגזרת שנייה:** עם `create_graph=True`, גם החישוב של הנגזרת נרשם בגרף, ואפשר לגזור אותו שוב. ל-$y = x^3$ ב-$x = 3$: הנגזרת הראשונה $3x^2 = 27$, והשנייה $6x = 18$. שימושי, למשל, ברשתות שלומדות לקיים משוואות פיזיקליות (PINNs).

> [!אמלק] אמל"ק
> - **קדימה:** PyTorch רושמת כל פעולה, ובונה **גרף חישובי** (DAG). **אחורה:** `backward()` עובר על הגרף בכיוון ההפוך.
> - **כלל השרשרת, צומת אחרי צומת:** נגזרת מקומית, כפול מה שהגיע מלמעלה. ב-$(w \cdot x + b)^2$: ‏$\frac{\partial L}{\partial w} = 28$.
> - **עלים** (`requires_grad=True`) הם המשקלים. כל תוצאה זוכרת מי יצר אותה (`grad_fn`), והנגזרת נשמרת ב-`.grad`.
> - **נגזרות מצטברות**, ולכן `zero_grad()` בכל צעד.
> - **בלי מעקב:** `no_grad()` בבדיקה (חוסך זיכרון), `detach()` כדי להתייחס לערך כקבוע. לא משנים במקום (`add_`) טנזורים במעקב.

## ראו גם

- [[ד - מימוש מאפס/15 - פונקציית טעות ו-Gradient Descent|פונקציית טעות ו-Gradient Descent]]: הנגזרות שחישבנו ביד, ולמה בכלל צריך אותן.
- [[ד - מימוש מאפס/18 - סיווג בינארי עם נוירון אחד#4.5 חישוב הגרדיאנט|חישוב הגרדיאנט]]: כלל השרשרת ביד, והבדיקה מול Autograd.
- [[ב - רשתות נוירונים/08 - פונקציות אקטיבציה|פונקציות אקטיבציה]]: הנגזרות המקומיות של סיגמואיד ו-ReLU, שזורמות בגרף.
- [[ו - PyTorch מבפנים/25 - אבני הבניין של רשת|אבני הבניין של רשת]]: הקומה הבאה, שכבות שמשקליהן עלים בגרף.
- [[ז - רשתות קונבולוציה/31 - איך CNN לומדת|איך CNN לומדת]]: אותו כלל שרשרת, דרך שכבות קונבולוציה ו-Pooling.
