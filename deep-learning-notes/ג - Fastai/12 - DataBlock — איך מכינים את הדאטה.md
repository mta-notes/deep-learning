---
publish: true
url: 03-fastai/12-datablock
description: "שכבות האבסטרקציה של הדאטה ב-Fastai, ובניית DataBlock צעד אחרי צעד על דאטהסט החתולים והכלבים (Oxford-IIIT Pet)."
---
# חלק 12: DataBlock: איך מכינים את הדאטה

ב[[ג - Fastai/11 - המודל הראשון — ציפור או לא#2.3 הכנת הדאטה: DataBlock|המודל הראשון]] כתבנו DataBlock שלם בבת אחת. כאן נבנה אותו **צעד אחרי צעד**, כדי לראות מה כל חלק עושה. הדוגמה מהמדריך של Fastai: להבדיל בין חתולים לכלבים.

## 3.1 ארבע רמות

| רמה | המחלקה ב-Fastai | מה היא עושה מתחת למכסה | בשביל מה |
| --- | --- | --- | --- |
| גבוהה | **DataBlock** | בונה Datasets ו-DataLoaders | התבנית: הגדרה מלאה של הדאטה |
| בינונית | **Datasets** | עוטפת פריטים וטרנספורמציות | יוצרת זוגות של קלט ותווית |
| נמוכה | **DataLoaders** | משתמשת ב-`DataLoader` של PyTorch | מקבצת לאצוות (Batches) ומעבירה ל-GPU |
| הכי נמוכה | Dataset / DataLoader של PyTorch | PyTorch טהור | הבסיס |

**DataBlock הוא רק תבנית.** הוא לא מכיל דאטה; הוא מתאר איך לבנות אותו. כשנותנים לו מקור (נתיב לתיקייה), הוא מייצר Datasets או DataLoaders.

## 3.2 הדאטהסט

**Oxford-IIIT Pet:** כ-7,000 תמונות של 37 גזעים של חתולים וכלבים. שם הקובץ הוא שם הגזע, ויש מוסכמה: **שם שמתחיל באות גדולה הוא חתול** (`Bengal_12.jpg`), ובאות קטנה, כלב (`samoyed_38.jpg`).

```python
from fastai.vision.all import *
path = untar_data(URLs.PETS)                  # מוריד ומחלץ את הדאטהסט
fnames = get_image_files(path/"images")       # רשימת כל נתיבי התמונות
```

## 3.3 בונים את ה-DataBlock

כל פרמטר של DataBlock עונה על שאלה אחת. מוסיפים אותם אחד אחד:

| פרמטר | השאלה | בדוגמה |
| --- | --- | --- |
| `get_items` | **איפה** הפריטים? | `get_image_files`: כל קובצי התמונה בתיקייה |
| `get_y` | **מה התווית** של כל פריט? | `label_func`: לפי האות הראשונה בשם הקובץ |
| `blocks` | **מאיזה סוג** הקלט והפלט? | `(ImageBlock, CategoryBlock)`: תמונה ← קטגוריה |
| `splitter` | **איך מחלקים** לאימון ולאימות? | `RandomSplitter()`: חלוקה אקראית, 20% לאימות |
| `item_tfms` | מה עושים **לכל פריט** לפני שמקבצים? | `Resize(224)`: כל התמונות באותו גודל |

> [!example]- הקוד, צעד אחרי צעד, עם מה שיוצא בכל שלב
> **DataBlock ריק.** בלי שום הגדרה, הוא מחזיר כל פריט כמו שהוא, גם כקלט וגם כפלט:
> ```python
> dblock = DataBlock()
> dsets = dblock.datasets(fnames)
> dsets.train[0]
> # (Path('.../images/staffordshire_bull_terrier_133.jpg'),
> #  Path('.../images/staffordshire_bull_terrier_133.jpg'))
> ```
>
> **`get_items`:** עכשיו אפשר לתת לו תיקייה, והוא מוצא בה את הקבצים בעצמו:
> ```python
> dblock = DataBlock(get_items=get_image_files)
> dsets = dblock.datasets(path/"images")
> ```
>
> **`get_y`:** פונקציה שמחלצת את התווית מהקובץ:
> ```python
> def label_func(fname):
>     return "cat" if fname.name[0].isupper() else "dog"
>
> dblock = DataBlock(get_items=get_image_files, get_y=label_func)
> dsets = dblock.datasets(path/"images")
> dsets.train[0]
> # (Path('.../images/german_shorthaired_199.jpg'), 'dog')
> ```
>
> **`blocks`:** אומר ל-Fastai לפתוח את הנתיב כתמונה, ולהפוך את המחרוזת לקטגוריה (מספר):
> ```python
> dblock = DataBlock(blocks=(ImageBlock, CategoryBlock),
>                    get_items=get_image_files,
>                    get_y=label_func)
> dsets = dblock.datasets(path/"images")
> dsets.train[0]
> # (PILImage mode=RGB size=424x500, TensorCategory(1))
> dsets.vocab
> # ['cat', 'dog']
> ```
> `vocab` הוא המילון של המחלקות: `TensorCategory(1)` הוא `'dog'`.
>
> **`splitter`:** בלעדיו הכול באימון. איתו יש גם `dsets.valid`:
> ```python
> dblock = DataBlock(blocks=(ImageBlock, CategoryBlock),
>                    get_items=get_image_files,
>                    get_y=label_func,
>                    splitter=RandomSplitter())
> ```
>
> **`item_tfms`, ו-DataLoaders:** כדי לקבץ תמונות לאצווה, כולן צריכות להיות באותו גודל:
> ```python
> dblock = DataBlock(blocks=(ImageBlock, CategoryBlock),
>                    get_items=get_image_files,
>                    get_y=label_func,
>                    splitter=RandomSplitter(),
>                    item_tfms=Resize(224))
> dls = dblock.dataloaders(path/"images")
> dls.show_batch(max_n=4)
> ```

> [!מלכודת] למה צריך `item_tfms`
> מודל מקבל **אצווה** של תמונות בבת אחת, כטנזור אחד. טנזור הוא מלבן, ולכן כל התמונות באצווה חייבות להיות באותו גודל. בלי `Resize`, יצירת האצווה נכשלת. אותו דבר בדיוק [[ו - PyTorch מבפנים/26 - מהדאטה עד מודל שמור#4.2 DataLoader: מדוגמאות לאצוות|ב-DataLoader של PyTorch]].

## 3.4 בחזרה לציפורים

עכשיו אפשר לקרוא את ה-DataBlock של [[ג - Fastai/11 - המודל הראשון — ציפור או לא|הציפורים]] כמו משפט: הקלט תמונה והפלט קטגוריה; הפריטים הם כל קובצי התמונה; 20% לאימות, עם `seed=42` כדי שהחלוקה תהיה זהה בכל הרצה; התווית היא **שם התיקייה** (`parent_label`, במקום `label_func`); וכל תמונה "נמעכת" ל-192 על 192 (`method='squish'`).

> [!אמלק] אמל"ק
> - **DataBlock = תבנית** שמתארת איך לבנות את הדאטה. מעליה Datasets (זוגות קלט-תווית), ומעליהם DataLoaders (אצוות, GPU).
> - חמש שאלות: `get_items` (איפה), `get_y` (מה התווית), `blocks` (איזה סוג), `splitter` (איך לחלק), `item_tfms` (מה לעשות לכל פריט).
> - `vocab` = רשימת המחלקות. `Resize` הכרחי כדי לקבץ תמונות לאצווה.

## ראו גם

- [[ג - Fastai/11 - המודל הראשון — ציפור או לא|ציפור או לא]]: ה-DataBlock בתוך מודל שלם.
- [[א - יסודות/06 - הדאטה וההכללה#6.4 Training, Validation, Test|Training, Validation, Test]]: למה צריך `splitter`.
- [[ה - רשתות ב-PyTorch/21 - Mini-batches ורגרסיה|Mini-batches]]: אותו רעיון של אצוות, ב-PyTorch עם `DataLoader`.
- [[א - יסודות/05 - עניין הייצוג|עניין הייצוג]]: התמונה הופכת לטנזור, והתווית למספר.
