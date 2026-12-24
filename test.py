import os
p=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
print(os.path.normpath(p))