package src.nn;

import java.util.List;

import src.autograd.Variable;


/*
Base class for layers and models
*/
public abstract class Module {
    public abstract List<Variable> parameters();

    public void zeroGrad() { for(final Variable parameter : parameters()) parameter.zeroGrad(); }
}
