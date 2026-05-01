class LLMRefiner:

    def __init__(self):
        self.dictionary = [
            "hello",
            "thank you",
            "i love you",
            "yes",
            "no",
            "please help",
            "sorry",
            "good",
            "bad"
        ]

    # 🔥 DP: edit distance
    def edit_distance(self, a, b):
        dp = [[0]*(len(b)+1) for _ in range(len(a)+1)]

        for i in range(len(a)+1):
            for j in range(len(b)+1):

                if i == 0:
                    dp[i][j] = j
                elif j == 0:
                    dp[i][j] = i
                elif a[i-1] == b[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(
                        dp[i-1][j],    # delete
                        dp[i][j-1],    # insert
                        dp[i-1][j-1]   # replace
                    )

        return dp[len(a)][len(b)]

    # 🔥 Find best sentence
    def refine(self, words):
        input_sentence = " ".join(words)

        best_match = ""
        min_cost = float("inf")

        for sentence in self.dictionary:
            cost = self.edit_distance(input_sentence, sentence)

            if cost < min_cost:
                min_cost = cost
                best_match = sentence

        return best_match