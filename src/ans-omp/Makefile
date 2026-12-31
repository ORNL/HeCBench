CC = icpx
CC_FLAGS = --std=c++17 -O3 -fiopenmp -fopenmp-targets=spir64 -D__STRICT_ANSI__

INC_DIR = include
SRC_DIR = src
OBJ_DIR = bin
EXEC_NAME = main

SRC_FILES := $(wildcard $(SRC_DIR)/*.cc)
OBJ_FILES := $(patsubst $(SRC_DIR)/%.cc,$(OBJ_DIR)/%.o,$(SRC_FILES))

$(EXEC_NAME): $(OBJ_FILES) 
	$(CC) $(CC_FLAGS) $(OBJ_FILES) -o $(EXEC_NAME)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cc
	$(CC) $(CC_FLAGS) -I $(INC_DIR) -c -o $@ $<

.PHONY: clean
clean:
	rm -f $(RM_FLAGS) $(OBJ_DIR)/*.o
	rm -f $(RM_FLAGS) $(OBJ_DIR)/*.obj
	rm -f $(RM_FLAGS) $(EXEC_NAME)

run: $(EXEC_NAME)
	$(LAUNCHER) ./$(EXEC_NAME) 10
