# Simple bhasha me: yeh project kya hai?

**Ek line me:** ek chhota AI jo product ka naam padh ke uska sahi HS/HSN code bata de.

## HS code kya hai?

Har product ka ek sarkari number hota hai. Jaise:
- Cotton t-shirt → 6109.10
- Steel pipe fitting → 7307.19

India me GST bill banate waqt yeh number (HSN code) lagta hai, aur export-import me bhi. Galat number daala toh fine lag sakta hai ya maal port pe atak jaata hai. Abhi log yeh number 5,000+ codes ki list me haath se dhoondhte hain.

## Hamara AI kya karega?

Tum likhoge: "men's cotton t-shirt"
AI bolega: "6109.10, aur yeh 4 aur ho sakte hain"

Agar description adhoori hai, toh AI bolega: "aur detail chahiye, jaise kapda cotton hai ya polyester?"

## Yeh idea achha kyun hai?

1. **Problem asli hai:** har GST business aur exporter ko roz chahiye.
2. **Bade AI bhi fail hote hain:** GPT-5 bhi sirf ~55% baar sahi 6-digit code deta hai.
3. **Free me achha chhota model nahi hai:** jo hain, woh sirf ek-do category ke liye hain.
4. **Data free me hai:** 18,000 asli customs faisle sahi codes ke saath.

## Kaam kaise hoga? (8 hafte)

| Hafta | Kya karenge |
| --- | --- |
| 1 | Data load karna, simple tareeke se pehla score nikalna |
| 2–3 | AI ko sikhana ki product ko sahi codes ke paas kaise dhoondhe |
| 4 | Doosra chhota AI jo top 20 me se sabse sahi chune |
| 5 | India ke 8-digit HSN codes jodna |
| 6 | Imaandari se test karna, galtiyan likhna |
| 7 | Demo website aur `pip install` package |
| 8 | Launch: LinkedIn, Reddit, YouTube video |

## Hiring manager ko kya dikhega?

"Maine ek chhota model banaya jo customs code dhoondhne me GPT-5 ke kareeb aata hai, laptop pe chalta hai, aur lagbhag free hai."

## Dhyan rakhna

Yeh AI sirf **suggestion** deta hai. Final code hamesha official list ya customs expert se confirm karna.
