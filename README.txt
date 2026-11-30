Analisi dataset auto usate

Il dataset che abbiamo utilizzato è pubblicamente disponibile su kaggle.com, la provenienza viene descritta come il risultato di un web scraping mirato del sito cars.com (sezione auto usate) eseguito nell'aprile del 2023. Sono state ricavate le caratteristiche di ogni singola macchina usata in vendita in quel momento. Non tutte le caratteristiche erano presenti, quelle mancanti (in particolare la carrozzeria) sono state ricavate combinando il modello della macchina con un dataset di modelli di macchine presente su github e disponibile pubblicamente, il risultato è il dataset che abbiamo chiamato combined.csv.

Dove trovare il dataset: il link google drive sottostante porta ad una cartella "dataset" in cui sono contenuti i due dataset di partenza "carsUS.csv" e "vehiclesDB.csv" e il dataset risultante "combined.csv". Per l'utilizzo dei vari notebook è successivamente avere l'ultimo riportato, gli altri due vengono condivisi per trasparenza.

https://drive.google.com/drive/folders/18EFQ8RWv83NjK_JF63NbNn4jxN8rXz_T?usp=sharing

Come far funzionare il notebook: scaricare il dataset combined.csv dal link soprastante e posizionarlo nella stessa posizione del resto dei file, se si preferisce posizionarlo altrove è sempre possibile modificare la path nel file "normalizza_readable.py".
