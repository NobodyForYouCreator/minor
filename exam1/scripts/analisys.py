from math import sqrt

class StanzaAnalysis:
    def __init__(self, text: str, is_russian: bool):
        self.text = text.replace("-", " - ").replace("—", " — ")
        self.forbidden_words = set()
        with open(f"scripts/dictionary/{'ru' if is_russian else 'en'}_forbidden_words.txt", "r", encoding="utf-8") as f:
            for line in f:
                self.forbidden_words.add(line.strip())
        self.repeat_words = set()
        with open(f"scripts/dictionary/{'ru' if is_russian else 'en'}_repeat_words.txt", "r", encoding="utf-8") as f:
            for line in f:
                self.repeat_words.add(line.strip())
        self.key_words = set()
        with open(f"scripts/dictionary/{'ru' if is_russian else 'en'}_key_words.txt", "r", encoding="utf-8") as f:
            for line in f:
                self.key_words.add(line.strip())
        self.mwc = []
        self.mwpc = 0
        self.avr = 0
        self.rep = 0
        self.dorw = 0

        self.kwc = 0
        self.dokw = 0

        self.ec = 0

        self.pc = 0

        self.s = None
        self.c = None

    def pause_density(self) -> int:
        if self.pc != 0:
            return self.pc
        words = self.text.replace("\n", " ")
        count = 0
        for i in words:
            if i in ",;.:!?—-":
                count += 1
        self.pc = count/len(self.text.split())
        return count/len(self.text.split())

    def exclamation_count(self) -> int:
        if self.ec != 0:
            return self.ec
        self.ec = self.text.count('!')/len(self.text.split())
        return self.ec

    def key_words_count(self) -> int:
        if self.kwc != 0:
            return self.kwc
        lines = self.text.split('\n')
        for i in lines:
            words = i.split()
            for word in words:
                word = word.lower()
                word = word.replace("ё", "е")
                for char in word:
                    if not char.isalpha():
                        word = word.replace(char, "")
                # print(word, end=" ")
                if word != "" and (word in self.key_words):
                    # print(word, end=" ")
                    self.kwc += 1
            # print()
        # print()
        return self.kwc
    
    def density_of_key_words(self) -> float:
        if self.dokw != 0.0:
            return self.dokw
        return self.key_words_count() / self.meaningful_words_repeat_count() 


    def rep_words_count(self) -> int:
        if self.rep != 0:
            return self.rep
        lines = self.text.split('\n')
        for i in lines:
            words = i.split()
            for word in words:
                word = word.lower()
                word = word.replace("ё", "е")
                for char in word:
                    if not char.isalpha():
                        word = word.replace(char, "")
                # print(word, end=" ")
                if word != "" and (word in self.repeat_words):
                    # print(word, end=" ")
                    self.rep += 1
        #     print()
        # print()
        return self.rep

    def density_of_repeat_words(self) -> float:
        if self.dorw != 0.0:
            return self.dorw
        return self.rep_words_count() / self.meaningful_words_repeat_count() 

    def meaningful_words_repeat_count(self) -> int:
        if self.mwpc != 0:
            return self.mwpc
        counter = 0
        lines = self.text.split('\n')
        for i in lines:
            words = i.split()
            for word in words:
                word = word.lower()
                word = word.replace("ё", "е")
                for char in word:
                    if not char.isalpha():
                        word = word.replace(char, "")
                if word != "" and (word in self.repeat_words or word not in self.forbidden_words):
                    # print(word, end=" ")
                    counter += 1
            # print('\n')
        self.mwpc = counter
        
        return counter

    def meaningful_words_count(self) -> list[int]:
        if self.mwc != []:
            return self.mwc
        counter = []
        lines = self.text.split('\n')
        for i in lines:
            c = 0
            words = i.split()
            for word in words:
                word = word.lower()
                word = word.replace("ё", "е")
                for char in word:
                    if not char.isalpha():
                        word = word.replace(char, "")
                if word != "" and word not in self.forbidden_words:
                    # print(word, end=" ")
                    c += 1
            counter.append(c)
            # print('\n')
        self.mwc = counter
        return counter

    def average(self) -> float:
        if self.avr != 0:
            return self.avr
        mn = self.meaningful_words_count()
        self.avr = sum(mn) / len(mn)
        return self.avr

    def sigma(self) -> float:
        mn = self.meaningful_words_count()
        ret = 0
        for i in mn:
            ret += (i - self.average())**2

        # print("+", ret)

        s = sqrt(ret/(len(mn)-1))
        return s
    
    def cv(self) -> float:
        s = self.sigma()
        return s / self.average() * 100

    def analyze(self):
        if self.s is None or self.c is None:
            self.pause_density()
            self.exclamation_count()
            self.key_words_count()
            self.density_of_key_words()
            self.rep_words_count()
            self.density_of_repeat_words()
            self.meaningful_words_repeat_count()
            self.meaningful_words_count()
            self.average()
            self.s = self.sigma()
            self.c = self.cv()

class PoemAnalysis:
    def __init__(self, text: str, is_russian: bool):
        self.text = text
        self.stanzas: list[StanzaAnalysis] = [StanzaAnalysis(stanza, is_russian) for stanza in text.split("\n\n")]
        self.dorws = [stanza.density_of_repeat_words() for stanza in self.stanzas]
        self.adorw = 0
        self.sn = 0
        self.cvn = 0

        self.hips = []
        self.hip = 0

    def average_density_of_repeat_words(self) -> float:
        if self.adorw != 0:
            return self.adorw
        self.adorw = sum(self.dorws) / len(self.dorws)
        return self.adorw
    
    def sigma_negative(self) -> float:
        if self.sn != 0:
            return self.sn
        for i in self.dorws:
            self.sn += (i - self.adorw) ** 2
        self.sn = sqrt(self.sn / (len(self.dorws)-1))
        return self.sn

    def cv_negative(self) -> float:
        if self.cvn != 0:
            return self.cvn
        self.cvn = self.sigma_negative() / self.average_density_of_repeat_words() * 100 if self.average_density_of_repeat_words() != 0 else 0
        return self.cvn

    def analyze(self):
        for stanza in self.stanzas:
            stanza.analyze()
        self.average_density_of_repeat_words()
        self.sigma_negative()
        self.cv_negative()
