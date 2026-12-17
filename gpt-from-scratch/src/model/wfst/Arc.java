package src.model.wfst;

/*
One weighted transition.
*/
public record Arc(int to, int input, int output, double weight) {}
