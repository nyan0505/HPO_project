# TODO include imports here
import matplotlib.pyplot as plt

temp = []
for _ in range(1000):
    conf = cs.sample_configuration()
    obj = bench.objective_function(conf)
    temp.append((conf["nrounds"], conf["subsample"], obj[0]["timetrain"]))
temp = np.array(temp)

plt.scatter(temp[:, 0], temp[:, 2])
plt.title("Timetrain vs. nrounds")
plt.show()
plt.title("Timetrain vs. nrounds")
plt.scatter(temp[:, 1], temp[:, 2])
plt.title("Timetrain vs. subsample")
plt.show()
plt.scatter(temp[:, 0] * temp[:, 1], temp[:, 2])
plt.title("Timetrain vs. nrounds*subsample")
plt.show()
