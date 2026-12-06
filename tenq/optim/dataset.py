import torch


class Dataset:
    def __init__(self,
                 feature: torch.Tensor,
                 label: torch.Tensor,
                 unique: bool = True,
                 *args,
                 **kwargs):
        """


        :param feature: torch.Tensor, feature of labeled data. Normally the index of a vectorized tensor.
        :param label: torch.Tensor, label of labeled data. Normally, the value of corresponded feature.
        :param unique: bool, True by default, whether force the feature to be unique. Recommended to use `unique=True`
        :param args: arguments
        :param kwargs: keyword arguments
        """

        self.feature = feature
        self.label = label
        self.unique = unique

        self.size_check()
        self.flush()

    def __len__(self):
        self.size_check()
        return len(self._feature)

    def __getitem__(self, idx):
        self.size_check()
        return self._feature[idx], self._label[idx]

    def __iter__(self):
        self.current = 0
        return self

    def __next__(self):
        if self.current >= len(self):
            raise StopIteration
        else:
            self.current += 1
            return self[self.current - 1]

    @property
    def feature(self):
        return self._feature

    @feature.setter
    def feature(self, feature):
        self._feature = feature

    @property
    def label(self):
        return self._label

    @label.setter
    def label(self, label):
        self._label = label

    @property
    def unique(self):
        return self._unique

    @unique.setter
    def unique(self, unique):
        self._unique = unique

    def size_check(self):
        assert self.feature.shape[0] == self.label.shape[0], 'label and data should have the same shape 0'
        return True

    def flush(self):
        if self.unique:
            _, inverse = torch.unique(self.feature, return_inverse=True, dim=0)
            position = torch.arange(len(inverse), device=inverse.device)
            index_uni = torch.full((int(inverse.max()) + 1,), len(inverse), device=inverse.device).scatter_reduce(0, inverse, position, reduce="amin")
            self.feature = self.feature[index_uni]
            self.label = self.label[index_uni]

