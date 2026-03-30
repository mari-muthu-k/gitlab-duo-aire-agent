from abc import ABC, abstractmethod

class Agent(ABC):
    @abstractmethod
    def chat(self):
        pass

    @abstractmethod
    def load_system_prompt(self):
        pass